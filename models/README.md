# The voice model

`wespeaker_en_voxceleb_resnet34_LM.onnx` is what **Double-check voices** uses to
tell speakers apart. NeoTranscribe didn't make it; this is an unmodified copy,
kept here so the feature doesn't depend on someone else's download page.

- **Model:** ResNet34-LM from [WeSpeaker](https://github.com/wenet-e2e/wespeaker),
  by Hongji Wang, Chengdong Liang, Shuai Wang, Zhengyang Chen, Binbin Zhang,
  Xu Xiang, Yanlei Deng and Yanmin Qian
- **Trained on:** [VoxCeleb](https://mm.kaist.ac.kr/datasets/voxceleb/)
- **License:** [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/),
  as stated in [WeSpeaker's documentation](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md).
  It comes with no warranty.
- **Copied from:** [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models),
  which published it in this form
- **SHA-256:** `ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b`
