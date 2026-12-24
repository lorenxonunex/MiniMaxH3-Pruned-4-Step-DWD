# Third-party models, code, and licenses

This repository does not contain MiniMax H3 weights, Qwen3-VL weights, the pi-H3 DWD adapter, or the separately trained SolH3DWDHead checkpoint. Obtain each file from its official source and follow its license before use. `NOTICE` is included for the MiniMax H3 materials used by the experiments.

## MiniMax H3 and pi-H3 adapter

The H3 base model and the pi-H3 DWD adapter are governed by the [MiniMax H3 Community License Agreement](https://huggingface.co/Lakonik/pi-H3/blob/main/LICENSE.md). The adapter is a MiniMax H3 model derivative. The agreement defines an applicable territory and distribution conditions; this repository is intended to remain private unless distribution rights and territory restrictions have been reviewed. The exact local adapter path used by the experiment is listed in the README.

The adapter repository's `LICENSE.md` and `NOTICE` are the authoritative license and attribution sources. A copy of that license is included at [`licenses/MINIMAX_H3_COMMUNITY_LICENSE.md`](licenses/MINIMAX_H3_COMMUNITY_LICENSE.md). They identify the adapter's relationship to MiniMax H3. This repository does not grant additional rights to those model materials.

## pi-H3 / LakonLab implementation

The `SolH3DWDHead` and hook implementation is based on the published architecture and adapter tensor layout from [Lakonik/LakonLab](https://github.com/Lakonik/LakonLab). The source repository is Apache-2.0 licensed; a copy of its license is included at [`licenses/LAKONLAB_APACHE_2.0.txt`](licenses/LAKONLAB_APACHE_2.0.txt). The model adapter weights themselves are not Apache-2.0; they are governed by the MiniMax H3 Community License above.

## Qwen3-VL

The runtime uses the Qwen3-VL 32B text encoder supplied for MiniMax H3. Qwen3-VL's code license is [Apache-2.0](https://github.com/QwenLM/Qwen3-VL/blob/main/LICENSE); model files are not included here.
