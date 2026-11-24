# Local speech activity evidence

Official Silero VAD JIT asset, vendored under MIT. No runtime download.

- Upstream: https://github.com/snakers4/silero-vad
- Commit: `bfa5f8cef40abb5de2bd4a2f4c3f22778172dfec`
- Source: `src/silero_vad/data/silero_vad.jit`
- Size: 2,241,404 bytes
- SHA256: `07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a`
- License: `LICENSE` (unaltered upstream MIT text)

Only the pinned bytes are loaded, locally on CPU, when optional PyTorch is
installed. Missing, modified or unusable weights leave conservative fallback
behavior. Voice activity does not establish word fidelity, foreground speaker
identity, absence of music or language-specific qualification.
