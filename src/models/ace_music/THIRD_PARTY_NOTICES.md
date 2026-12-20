# ACE Music cover and continuation port notices

`src/models/ace_music/score.cpp` and `include/engine/models/ace_music/score.h` port the ABC score
handling and the plan-field forcing of acemusic.cpp (https://github.com/ServeurpersoCom/acemusic.cpp,
commit dbb044998390fff8ed4968df3956b4144d87fda8, `src/prompt.h`, `src/stages.h`), used under its MIT
license below. The cover and continuation code in `src/models/ace_music/session.cpp` follows the
stages of acemusic.cpp's `src/stages.h`, `src/render.h` and `src/pipeline.h` and is marked there.
Changes: the code runs on the audio.cpp session, tokenizer and renderer, the text helpers handle ASCII
whitespace only, and the plan checks return the forced plan instead of writing through a pointer.

MIT License

Copyright (c) 2023-2026 The acemusic.cpp authors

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
