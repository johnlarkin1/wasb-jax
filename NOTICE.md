# Third-party notices

wasb-jax is a port of the WASB ball detector from
[nttcom/WASB-SBDT](https://github.com/nttcom/WASB-SBDT), which is MIT licensed
(`LICENSE.md` in that repository, read on 2026-11-26).

- `src/wasb_jax/model.py`, `layers.py` and `config.py` are a reimplementation in Flax of that repository's
  `src/models/hrnet.py`.
- `parity/reference/hrnet_torch.py` is an unmodified copy of `src/models/hrnet.py`, taken from
  the `main` branch on 2026-11-26 (sha256 `862ce90279a44ad19dd0590e073a8089c1cf4bd79eca0930189dda9106fa83f5`).
  It is used only as the reference in the parity tests and is not part of the installed package.

That file's own header reads "Copyright (c) Microsoft. Licensed under the MIT License. Written
by Bin Xiao. Modified by Bowen Cheng." It derives from Microsoft's HRNet code.

## MIT License

Copyright (c) 2023 NTT Communications Corporation

Copyright (c) Microsoft

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Model weights

This repository contains no model weights. See "Weights and licences" in the README.
