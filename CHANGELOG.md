# Auto for Ideogram 4 and 4.6

## 25 December 2026

- **Auto** chooses PRICE for Ideogram 4 and the installed Forge Spectrum for 4.6 on both generation tabs.
- **Exact** turns off both methods. **Off** keeps Forge's manual settings.
- PRICE matches the current settings before reusing calibration. It recognizes a reloaded unconditional LoRA and handles the known first-step adapter separately. It keeps the first three and last sampling steps exact.

## What was checked

107 automated checks passed locally across the two extensions. They covered model selection, calibration, cancellation, memory errors, image editing, progress and saving. Both tabs exposed Auto in the running Forge interface.

Earlier RTX 5090 checks used the methods individually, before Auto was added. In one 1024 × 1024 Ideogram 4 generation, a repeat without acceleration took 18.70 seconds, PRICE took 16.54 seconds after calibration, and calibration itself took 35.24 seconds. A 1024 × 1024 Ideogram 4.6 reference edit took 3.62 seconds on a repeat without acceleration and 3.39 seconds with Spectrum.

These are individual examples. The final Auto release did not get a fresh full-resolution GPU comparison. Speed and output can vary. Other model families are unverified.

