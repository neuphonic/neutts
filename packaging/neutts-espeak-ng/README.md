# neutts-espeak-ng

[eSpeak NG](https://github.com/espeak-ng/espeak-ng) built from commit
[`69bfd1ef`](https://github.com/espeak-ng/espeak-ng/tree/69bfd1efde0236654ccc117a28d04aef27673a30) (version 1.52.0.1),
as a shared library with its `espeak-ng-data` folder. It is the same build that neutts 1.2.0 to 1.4.1 bundled, so
NeuTTS-Air, NeuTTS-Nano and NeuTTS-2E get the phonemes they were made for. `pip install "neutts[torch]"` installs it.

```python
import neutts_espeak_ng

neutts_espeak_ng.get_library_path()  # the libespeak-ng shared library
neutts_espeak_ng.get_data_path()     # its espeak-ng-data folder
```

The package contains no Python bindings. Load the library yourself, for example with
[phonemizer](https://github.com/bootphon/phonemizer): `EspeakWrapper.set_library(get_library_path())`, and set
`ESPEAK_DATA_PATH` to `get_data_path()`.

## Licence

eSpeak NG is released under the GNU General Public License, version 3 or later ([COPYING](COPYING)), and so is this
package. Its `getopt.c` for Windows is under a 2-clause BSD licence (`COPYING.BSD2`). The wheels also carry eSpeak NG's
`COPYING.APACHE` and `COPYING.UCD`, and the licence of [sonic](https://github.com/waywardgeek/sonic), whose source
eSpeak NG's build reads but which this build does not link.

The source distribution (sdist) of this package contains the complete corresponding source: eSpeak NG at
`69bfd1ef`, sonic at `fbf75c3d`, and the build files (`pyproject.toml`, `CMakeLists.txt`, `fetch_sources.sh`).
To rebuild a wheel from it: `pip wheel neutts_espeak_ng-1.52.0.1.tar.gz` (needs a C compiler and CMake 3.26 or later).
