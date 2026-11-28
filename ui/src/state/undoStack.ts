// Generic immutable bounded Undo/Redo stack designed for unit overrides,
// spectral repairs, and studio rack parameter snapshots with RX 12-style
// navigable history metadata.

export const DEFAULT_UNDO_MAX_DEPTH = 50;

export interface UndoEntryMeta {
  /** Short human-readable action label (e.g. "HPF 90 Hz", "Podcast preset"). */
  label?: string | undefined;
  /** Epoch milliseconds when this state was recorded. Defaults to Date.now(). */
  timestamp?: number | undefined;
  /** Optional secondary detail (e.g. parameter delta or frequency range). */
  detail?: string | undefined;
}

export interface ResolvedUndoEntryMeta {
  readonly label?: string | undefined;
  readonly timestamp: number;
  readonly detail?: string | undefined;
}

export interface UndoHistoryEntry<T> {
  /** Zero-based chronological position across [...past, present, ...future]. */
  readonly index: number;
  readonly state: T;
  readonly label?: string | undefined;
  readonly timestamp: number;
  readonly detail?: string | undefined;
  readonly isCurrent: boolean;
  readonly isFuture: boolean;
}

export interface UndoStackOptions<T> {
  /** Maximum number of past (and future) states retained. Defaults to 50. */
  maxDepth?: number | undefined;
  /** Optional equality predicate to skip no-op pushes. Defaults to Object.is. */
  equals?: ((a: T, b: T) => boolean) | undefined;
  /** Optional metadata describing the initial snapshot. */
  initialMeta?: UndoEntryMeta | undefined;
}

function freezeMeta(meta?: UndoEntryMeta, fallbackTimestamp?: number): ResolvedUndoEntryMeta {
  const ts =
    meta?.timestamp !== undefined && Number.isFinite(meta.timestamp)
      ? meta.timestamp
      : (fallbackTimestamp ?? Date.now());
  return Object.freeze({
    timestamp: ts,
    ...(meta?.label !== undefined ? { label: meta.label } : {}),
    ...(meta?.detail !== undefined ? { detail: meta.detail } : {}),
  });
}

function normalizeMetaList(
  count: number,
  provided: readonly ResolvedUndoEntryMeta[] | undefined,
  keepFromTail: boolean,
  maxDepth: number,
): readonly ResolvedUndoEntryMeta[] {
  const effectiveCount = Math.min(count, maxDepth);
  if (provided && provided.length === count) {
    const sliced =
      provided.length > maxDepth
        ? keepFromTail
          ? provided.slice(provided.length - maxDepth)
          : provided.slice(0, maxDepth)
        : [...provided];
    return Object.freeze(sliced);
  }
  const now = Date.now();
  const filled: ResolvedUndoEntryMeta[] = [];
  for (let i = 0; i < effectiveCount; i++) {
    filled.push(provided?.[i] ?? freezeMeta(undefined, now));
  }
  return Object.freeze(filled);
}

/**
 * Immutable generic Undo/Redo stack.
 *
 * Every mutating operation (`push`, `undo`, `redo`, `jumpTo`, `clear`, `replacePresent`)
 * returns a fresh `UndoStack<T>` instance without mutating prior instances, so
 * it integrates cleanly with React state and Zustand stores.
 */
export class UndoStack<T> {
  readonly past: readonly T[];
  readonly present: T;
  readonly future: readonly T[];
  readonly maxDepth: number;
  private readonly equals: (a: T, b: T) => boolean;
  private readonly pastMeta: readonly ResolvedUndoEntryMeta[];
  private readonly presentMeta: ResolvedUndoEntryMeta;
  private readonly futureMeta: readonly ResolvedUndoEntryMeta[];

  constructor(
    present: T,
    options?: UndoStackOptions<T>,
    past: readonly T[] = [],
    future: readonly T[] = [],
    pastMeta?: readonly ResolvedUndoEntryMeta[],
    presentMeta?: ResolvedUndoEntryMeta,
    futureMeta?: readonly ResolvedUndoEntryMeta[],
  ) {
    const maxDepth = options?.maxDepth ?? DEFAULT_UNDO_MAX_DEPTH;
    if (!Number.isInteger(maxDepth) || maxDepth < 1) {
      throw new RangeError(`UndoStack maxDepth must be a positive integer, got ${String(maxDepth)}`);
    }

    this.maxDepth = maxDepth;
    this.equals = options?.equals ?? Object.is;
    this.present = present;
    this.past = Object.freeze(past.length > maxDepth ? past.slice(past.length - maxDepth) : [...past]);
    this.future = Object.freeze(future.length > maxDepth ? future.slice(0, maxDepth) : [...future]);
    this.pastMeta = normalizeMetaList(past.length, pastMeta, true, maxDepth);
    this.presentMeta = presentMeta ?? freezeMeta(options?.initialMeta);
    this.futureMeta = normalizeMetaList(future.length, futureMeta, false, maxDepth);
    Object.freeze(this);
  }

  static create<T>(initial: T, options?: UndoStackOptions<T>): UndoStack<T> {
    return new UndoStack<T>(initial, options);
  }

  get canUndo(): boolean {
    return this.past.length > 0;
  }

  get canRedo(): boolean {
    return this.future.length > 0;
  }

  get undoCount(): number {
    return this.past.length;
  }

  get redoCount(): number {
    return this.future.length;
  }

  /** Index of `present` within `entries` (`0` when no past steps exist). */
  get currentIndex(): number {
    return this.past.length;
  }

  /** Total number of navigable history snapshots (`past + present + future`). */
  get length(): number {
    return this.past.length + 1 + this.future.length;
  }

  /** Metadata attached to the active `present` state. */
  get meta(): ResolvedUndoEntryMeta {
    return this.presentMeta;
  }

  /** Chronological view of every snapshot in the stack (past -> present -> future). */
  get entries(): readonly UndoHistoryEntry<T>[] {
    const list: UndoHistoryEntry<T>[] = [];
    for (let i = 0; i < this.past.length; i++) {
      const m = this.pastMeta[i]!;
      list.push(
        Object.freeze({
          index: i,
          state: this.past[i]!,
          timestamp: m.timestamp,
          ...(m.label !== undefined ? { label: m.label } : {}),
          ...(m.detail !== undefined ? { detail: m.detail } : {}),
          isCurrent: false,
          isFuture: false,
        }),
      );
    }
    const curIdx = this.past.length;
    list.push(
      Object.freeze({
        index: curIdx,
        state: this.present,
        timestamp: this.presentMeta.timestamp,
        ...(this.presentMeta.label !== undefined ? { label: this.presentMeta.label } : {}),
        ...(this.presentMeta.detail !== undefined ? { detail: this.presentMeta.detail } : {}),
        isCurrent: true,
        isFuture: false,
      }),
    );
    for (let j = 0; j < this.future.length; j++) {
      const m = this.futureMeta[j]!;
      list.push(
        Object.freeze({
          index: curIdx + 1 + j,
          state: this.future[j]!,
          timestamp: m.timestamp,
          ...(m.label !== undefined ? { label: m.label } : {}),
          ...(m.detail !== undefined ? { detail: m.detail } : {}),
          isCurrent: false,
          isFuture: true,
        }),
      );
    }
    return Object.freeze(list);
  }

  /** Push a new state, clearing the redo branch and enforcing `maxDepth`. */
  push(next: T, meta?: UndoEntryMeta): UndoStack<T> {
    if (this.equals(this.present, next)) {
      return this;
    }
    const trim = this.past.length >= this.maxDepth;
    const nextPast = trim
      ? [...this.past.slice(this.past.length - this.maxDepth + 1), this.present]
      : [...this.past, this.present];
    const nextPastMeta = trim
      ? [...this.pastMeta.slice(this.pastMeta.length - this.maxDepth + 1), this.presentMeta]
      : [...this.pastMeta, this.presentMeta];

    return new UndoStack<T>(
      next,
      { maxDepth: this.maxDepth, equals: this.equals },
      nextPast,
      [],
      nextPastMeta,
      freezeMeta(meta),
      [],
    );
  }

  /** Step backward by one snapshot. Returns `this` if nothing can be undone. */
  undo(): UndoStack<T> {
    if (this.past.length === 0) {
      return this;
    }
    const previous = this.past[this.past.length - 1]!;
    const previousMeta = this.pastMeta[this.pastMeta.length - 1]!;
    const nextPast = this.past.slice(0, -1);
    const nextPastMeta = this.pastMeta.slice(0, -1);
    const nextFuture = [this.present, ...this.future].slice(0, this.maxDepth);
    const nextFutureMeta = [this.presentMeta, ...this.futureMeta].slice(0, this.maxDepth);

    return new UndoStack<T>(
      previous,
      { maxDepth: this.maxDepth, equals: this.equals },
      nextPast,
      nextFuture,
      nextPastMeta,
      previousMeta,
      nextFutureMeta,
    );
  }

  /** Step forward by one snapshot. Returns `this` if nothing can be redone. */
  redo(): UndoStack<T> {
    if (this.future.length === 0) {
      return this;
    }
    const nextPresent = this.future[0]!;
    const nextPresentMeta = this.futureMeta[0]!;
    const nextFuture = this.future.slice(1);
    const nextFutureMeta = this.futureMeta.slice(1);
    const trim = this.past.length >= this.maxDepth;
    const nextPast = trim
      ? [...this.past.slice(this.past.length - this.maxDepth + 1), this.present]
      : [...this.past, this.present];
    const nextPastMeta = trim
      ? [...this.pastMeta.slice(this.pastMeta.length - this.maxDepth + 1), this.presentMeta]
      : [...this.pastMeta, this.presentMeta];

    return new UndoStack<T>(
      nextPresent,
      { maxDepth: this.maxDepth, equals: this.equals },
      nextPast,
      nextFuture,
      nextPastMeta,
      nextPresentMeta,
      nextFutureMeta,
    );
  }

  /**
   * Jump directly to any chronological index in `entries` (`0 .. length - 1`).
   * Returns `this` when `index` is out of range, non-integer, or already current.
   */
  jumpTo(index: number): UndoStack<T> {
    const total = this.length;
    if (!Number.isInteger(index) || index < 0 || index >= total || index === this.past.length) {
      return this;
    }
    const allStates: T[] = [...this.past, this.present, ...this.future];
    const allMeta: ResolvedUndoEntryMeta[] = [...this.pastMeta, this.presentMeta, ...this.futureMeta];
    const nextPast = allStates.slice(0, index);
    const nextPresent = allStates[index]!;
    const nextFuture = allStates.slice(index + 1);
    const nextPastMeta = allMeta.slice(0, index);
    const nextPresentMeta = allMeta[index]!;
    const nextFutureMeta = allMeta.slice(index + 1);

    return new UndoStack<T>(
      nextPresent,
      { maxDepth: this.maxDepth, equals: this.equals },
      nextPast,
      nextFuture,
      nextPastMeta,
      nextPresentMeta,
      nextFutureMeta,
    );
  }

  /**
   * Replace `present` in place without recording an undo entry (useful for
   * coalescing continuous slider drags before committing a checkpoint).
   */
  replacePresent(next: T, meta?: UndoEntryMeta): UndoStack<T> {
    if (this.equals(this.present, next) && meta === undefined) {
      return this;
    }
    const nextMeta =
      meta !== undefined
        ? freezeMeta(
            {
              label: meta.label ?? this.presentMeta.label,
              detail: meta.detail ?? this.presentMeta.detail,
              timestamp: meta.timestamp ?? this.presentMeta.timestamp,
            },
            this.presentMeta.timestamp,
          )
        : this.presentMeta;

    return new UndoStack<T>(
      next,
      { maxDepth: this.maxDepth, equals: this.equals },
      this.past,
      this.future,
      this.pastMeta,
      nextMeta,
      this.futureMeta,
    );
  }

  /**
   * Drop all undo/redo history while keeping `present` (or resetting `present`
   * to `nextPresent` when supplied).
   */
  clear(nextPresent?: T, meta?: UndoEntryMeta): UndoStack<T> {
    const targetPresent = arguments.length > 0 ? (nextPresent as T) : this.present;
    if (
      this.past.length === 0 &&
      this.future.length === 0 &&
      this.equals(this.present, targetPresent) &&
      meta === undefined
    ) {
      return this;
    }
    return new UndoStack<T>(
      targetPresent,
      { maxDepth: this.maxDepth, equals: this.equals },
      [],
      [],
      [],
      meta !== undefined ? freezeMeta(meta) : this.presentMeta,
      [],
    );
  }
}

export function createUndoStack<T>(initial: T, options?: UndoStackOptions<T>): UndoStack<T> {
  return UndoStack.create(initial, options);
}

/**
 * Shallow value equality helper for flat parameter objects (such as
 * `StudioRackSettings` or per-unit override maps).
 */
export function shallowRecordEqual<T extends object>(a: T, b: T): boolean {
  if (Object.is(a, b)) return true;
  const keysA = Object.keys(a) as (keyof T)[];
  const keysB = Object.keys(b) as (keyof T)[];
  if (keysA.length !== keysB.length) return false;
  for (const key of keysA) {
    if (!Object.prototype.hasOwnProperty.call(b, key) || !Object.is(a[key], b[key])) {
      return false;
    }
  }
  return true;
}
