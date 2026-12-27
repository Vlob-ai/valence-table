# Third-party notices

The [MIT license](LICENSE) covers the code and example data in this repository. No third-party packages, model weights, datasets or GPU utilities are bundled. The direct dependencies below use permissive licenses. No GPL or other copyleft dependency is required by the source code.

| Component and upstream attribution | Use | Upstream license |
| --- | --- | --- |
| [NumPy developers](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | Runtime vector operations | BSD-3-Clause |
| [Sentence Transformers contributors](https://github.com/huggingface/sentence-transformers/blob/main/LICENSE) | Optional sentence encoder | Apache-2.0 |
| [Hugging Face Transformers contributors](https://github.com/huggingface/transformers/blob/main/LICENSE) | Optional tokenizer and encoder | Apache-2.0 |
| [PyTorch contributors](https://github.com/pytorch/pytorch/blob/main/LICENSE) | Optional CPU inference | BSD-3-Clause with additional notices for bundled components |
| [Sentence Transformers all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Optional external model | Apache-2.0 |
| [psutil contributors](https://github.com/giampaolo/psutil/blob/master/LICENSE) | Optional system counters | BSD-3-Clause |

Python supplies the SQLite interface. The optional GPU sample reads the separately installed NVIDIA management utility under its own terms. Users who redistribute an environment, model or wheel should preserve the applicable copyright, license and NOTICE files, including notices for native libraries in the particular distribution. The dependency list above describes direct upstream projects only.
