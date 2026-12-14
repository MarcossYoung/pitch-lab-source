# Third-party notices

Pitch Lab is released under the GNU Affero General Public License v3.0 (see LICENSE). It includes or builds on the work below.

## Training data for the player detector (`weights/`)

Four public datasets from Roboflow Universe, each labelled CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) by
its uploader. Changes made: the images were filtered and relabelled into the classes player, referee and ball, and used
to fine-tune the model. The images themselves are not distributed here.

- https://universe.roboflow.com/jfc/rugby-matches
- https://universe.roboflow.com/evidence-informed-performance/rugby-referee
- https://universe.roboflow.com/university-of-tokyo-eqewd/rugby-model
- https://universe.roboflow.com/ana-workspace/rugby-9wam6

## YOLOv8 and Ultralytics

The detector is a fine-tuned YOLOv8s, made with Ultralytics (https://github.com/ultralytics/ultralytics), AGPL-3.0.
The base weights and the fine-tuned weights are distributed under AGPL-3.0 (see LICENSE).

## onnxruntime-web 1.31.1

https://github.com/microsoft/onnxruntime, MIT licence. Served beside the published page in `detector/`.

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## JSZip 3.10.1

https://github.com/Stuk/jszip, used under the MIT licence (dual MIT or GPL-3.0). It includes pako (MIT).
Full text: `src/videoanalyst/labeling_app/static/vendor/jszip-LICENSE.markdown` (`jszip-LICENSE.markdown` in the site).
