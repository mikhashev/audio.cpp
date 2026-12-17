# YuE2 audio tokenizer port notices

`src/models/yue2/audio_tokenizer.cpp`, `src/models/yue2/audio_tokenizer_windowing.h` and
`include/engine/models/yue2/audio_tokenizer.h` port the audio tokenizer of yue2.cpp
(https://github.com/ServeurpersoCom/yue2.cpp, commit 18445cbf8093d7435ea1d2fd029a12c58d96febb,
`src/audio-tokenizer.h`), used under its MIT license below. Changes: the head is built from
audio.cpp framework modules, MERT runs on the SheetSage2 encoder runtime instead of
`src/mert.h`, the mel frontend uses the framework STFT, and attention is explicit F32.

MIT License

Copyright (c) 2023-2026 The yue2.cpp authors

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
