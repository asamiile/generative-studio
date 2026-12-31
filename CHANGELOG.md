# Changelog

## [1.0.0](https://github.com/asamiile/generative-studio/compare/v0.3.1...v1.0.0) (2026-12-31)


### ⚠ BREAKING CHANGES

* the FastAPI backend, Next.js frontend and Docker setup are gone. Local Ollama prompt expansion and Stability AI images have no replacement; Stability AI retired its image API on 2026-12-10.

### Features

* add Colab notebooks for image generation ([845a8ce](https://github.com/asamiile/generative-studio/commit/845a8ce8eecefb6f1f128b9ad3231f38f744349f))
* remove the local web app ([7de9a9a](https://github.com/asamiile/generative-studio/commit/7de9a9ad52f9438f2c4729449003d949f5cc2426))
* show candidates in a labeled two-column grid ([b572b5d](https://github.com/asamiile/generative-studio/commit/b572b5d059e27a174a346642d33a442add5e0723))

## [0.3.1](https://github.com/asamiile/generative-studio/compare/v0.3.0...v0.3.1) (2026-12-30)


### Bug Fixes

* **deps:** bump the minor-and-patch group across 1 directory with 15 updates ([#33](https://github.com/asamiile/generative-studio/issues/33)) ([f60d8f4](https://github.com/asamiile/generative-studio/commit/f60d8f40fdaed3586c3cc03ae801ea1adbb03755))
* **deps:** bump the python-dependencies group in /backend with 8 updates ([#35](https://github.com/asamiile/generative-studio/issues/35)) ([75ebba7](https://github.com/asamiile/generative-studio/commit/75ebba721efd8f6c17c438ecc7ef9c60f4d61654))
* use undici's own fetch for backendFetch's long-timeout dispatcher ([101bc62](https://github.com/asamiile/generative-studio/commit/101bc626acec51d6041fa271b1bfe2a6f928562d))
* use undici's own fetch for backendFetch's long-timeout dispatcher ([674199a](https://github.com/asamiile/generative-studio/commit/674199af9f641d743f20c5c31000e460bbbb7872))

## [0.3.0](https://github.com/asamiile/generative-app/compare/v0.2.0...v0.3.0) (2026-08-10)


### Features

* add SQLite web browser for history.db and update navigation str… ([370bb1e](https://github.com/asamiile/generative-app/commit/370bb1e58e344c417b26494482babbe17721b213))
* add SQLite web browser for history.db and update navigation structure ([89efbed](https://github.com/asamiile/generative-app/commit/89efbedabc9afc1f3705422ba7395e1ecd6c5984))
* implement retry functionality for previews and update finalize logic ([55d3083](https://github.com/asamiile/generative-app/commit/55d3083693b34bd3d625269fd5cb0915f318fb11))
* update logo SVG in Nav component for improved design ([39a8599](https://github.com/asamiile/generative-app/commit/39a85991b10777236166567dbaea04ce957d2181))

## [0.2.0](https://github.com/asamiile/generative-app/compare/v0.1.0...v0.2.0) (2026-08-08)


### Features

* add release automation with Release Please and initial configuration files ([2679d55](https://github.com/asamiile/generative-app/commit/2679d5548523d374f5dfc2948b8349c0f10a727f))
* add tests for authentication and history endpoints, update .gitignore, and enhance README ([0a98c83](https://github.com/asamiile/generative-app/commit/0a98c833c264cc45bff000490064e3159b417f6e))
* implement backend for generative image application with FastAPI and Alembic ([a52550c](https://github.com/asamiile/generative-app/commit/a52550ceaa950e3d0e55f2dfbcef463d0f79a42e))
