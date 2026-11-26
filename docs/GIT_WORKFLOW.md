# Git akışı

- `main`: yalnızca kararlı, etiketli sürümler (`v1.0.0`)
- `develop`: entegrasyon; tüm özellikler buraya birleşir
- `feature/*`, `docs/*`, `fix/*`: `develop`'tan açılır, Pull Request ile `develop`'a döner
- `release/*`: `develop` → `main` öncesi son kontroller

Commit mesajları [Conventional Commits](https://www.conventionalcommits.org/):
`feat(core): ...`, `fix(gui): ...`, `test: ...`, `docs: ...`, `chore: ...`

GitHub'da `main` ve `develop` için branch protection açın (PR zorunlu, CI geçmeli).
