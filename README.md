# Upscale

A free photo upscaler that runs entirely in the browser (2x / 4x). Static site for GitHub Pages.

Built with UpscalerJS (MIT) and TensorFlow.js (Apache-2.0), using the esrgan-slim x2 and x4 models (MIT).

## Password lock

The HTML pages are stored encrypted. To edit them: `SITE_PASS=.... node lock.mjs open`, edit, then
`SITE_PASS=.... node lock.mjs lock` before committing. The password is not kept in this repository.
