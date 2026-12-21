# Native SenseVoice runner

This standalone Swift runner loads the CoreML SenseVoiceSmall conversion without
the full FluidAudio package. It uses the CPU for the FP32 frontend and the Apple
Neural Engine for the FP16 encoder. The converted FP16 encoder is not reliable on
the CPU/GPU path.

Build from the project root with Xcode command-line tools installed:

~~~sh
sh native/build.sh
.build/sensevoice-coreml --help
~~~

The module cache and executable remain in the project-local .build directory.

## Models

Put these files in models/sensevoice-coreml:

~~~text
vocab.json
SenseVoicePreprocessor.mlmodelc/analytics/coremldata.bin
SenseVoicePreprocessor.mlmodelc/coremldata.bin
SenseVoicePreprocessor.mlmodelc/model.mil
SenseVoicePreprocessor.mlmodelc/weights/weight.bin
SenseVoiceSmall.mlmodelc/analytics/coremldata.bin
SenseVoiceSmall.mlmodelc/coremldata.bin
SenseVoiceSmall.mlmodelc/model.mil
SenseVoiceSmall.mlmodelc/weights/weight.bin
~~~

Source: FluidInference/sensevoice-small-coreml, revision
74bdbe74b2258f25b5400db72f6cbfbef7c74ded, on Hugging Face. The runner never
downloads files automatically.

## Interface

Input audio is raw little-endian float32 PCM, mono, 16 kHz, with normalized sample
amplitudes. The runner rejects empty files, malformed floats, nonfinite samples,
and chunks exceeding 30 seconds. It pads clips shorter than the compiled
frontend's 200 ms minimum with silence; returned duration is the original duration.

~~~sh
.build/sensevoice-coreml --audio audio.f32 --language auto --timestamps
.build/sensevoice-coreml --serve --model-dir models/sensevoice-coreml
~~~

In server mode send one JSON object per line:

~~~json
{"id":"chunk-1","audio_path":"/absolute/audio.f32","language":"auto","use_itn":true,"timestamps":true}
~~~

The language, use_itn, and timestamps fields default to auto, true, and false.
The id value is optional and echoed unchanged. Language choices are auto, zh,
en, yue, ja, and ko.

Each request produces exactly one immediately written JSON response on stdout:

~~~json
{"id":"chunk-1","ok":true,"text":"Hello.","language":"en","duration":1.2,"inference_seconds":0.02,"timing_kind":"ctc","tokens":[{"text":" Hello","start":0.12,"end":0.3},{"text":".","start":0.9,"end":0.96}]}
~~~

Token times are relative to the current chunk. They reflect approximate CTC
activation intervals, using the model's 60 ms low-frame-rate stride after
excluding the four query frames. They are not forced alignment or precise word
boundaries. SentencePiece token spaces are retained so concatenating token text
and trimming whitespace reproduces text.

With --serve --ready, the process emits one startup object after loading:

~~~json
{"ok":true,"ready":true,"load_seconds":0.5}
~~~

This allows callers to measure model load time separately from transcription.
The --ready flag is optional and valid only with --serve.

Per-request errors return an object with ok:false and error, plus the original
id if supplied; the server continues. Startup errors use the same form without
id and exit with status 1. No startup acknowledgement is emitted by default. The process
exits cleanly on stdin EOF. The inference_seconds field includes frontend,
encoder, and decoding, but excludes initial model loading and audio file reading.

## Attribution

Model: SenseVoiceSmall by FunAudioLLM/Alibaba, distributed under its upstream
SenseVoice model terms. CoreML conversion and frontend behavior: FluidInference
SenseVoice conversion and FluidAudio. The model weights have their own license;
this runner does not change those terms.

The pipeline adapts FluidAudio's Apache-2.0 SenseVoiceManager. Its license is
included in LICENSE.FluidAudio. Local additions provide the standalone CLI,
persistent JSONL protocol, strict input validation, and CTC timing spans.

References:

- <https://github.com/FunAudioLLM/SenseVoice>
- <https://github.com/FluidInference/FluidAudio>
- <https://huggingface.co/FluidInference/sensevoice-small-coreml>
