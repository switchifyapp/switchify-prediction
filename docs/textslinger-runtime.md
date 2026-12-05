# TextSlinger runtime

Switchify PC's word suggestions come from [TextSlinger](https://github.com/kdv123/textslinger):
its n-gram model on every platform, and on Windows x64 and Apple Silicon also EleutherAI's GPT-Neo 125M,
run as a TextSlinger neural model, which reads the whole context. This repository builds the
runtime it bundles, for each platform, and publishes it with each release as
`textslinger-runtime-<target>.zip` plus a `.sha256` file. Switchify PC pins the
archive by hash at build time. Installed apps never download it.

## What is inside

| Path | Contents |
|---|---|
| `python.exe` or `bin/python3.12` | Standalone CPython 3.12.16 from python-build-standalone 20261110, without tests, tkinter, idlelib, ensurepip, lib2to3 or turtledemo |
| site-packages | numpy, textslinger and KenLM. On Windows x64 and Apple Silicon also CPU PyTorch, transformers and the rest of TextSlinger's `llm` packages, from `textslinger/neural-<target>.txt` |
| `model/mix_case_c4_0.90_subtitle_0.75_12gram_4e-9.kenlm` | The binary mixed-case 12-gram character model (letters in both cases, apostrophe and space), redistributed with the TextSlinger authors' permission |
| `model/gpt-neo-125m/` | Windows x64 and Apple Silicon. GPT-Neo 125M by EleutherAI (MIT), converted to bf16 safetensors with its output weights stored once; its tokenizer files are unchanged |
| `model/words.tsv` | Windows x64 and Apple Silicon. `word<TAB>log10 frequency` for the words TextSlinger's mixed-case word unigram model gives at least 10^-7.5, spelled with letters and apostrophes |
| `msvcp140.dll` and the other Visual C++ runtime files | Windows x64 only. The parts PyTorch needs that its wheel does not ship, copied from Visual Studio as one matching set that also replaces the interpreter's own copies, so no Visual C++ Redistributable is needed |
| `manifest.json` | Target, interpreter and model paths, the model's alphabet, component versions, and on Windows x64 and Apple Silicon a `neural` entry with the neural model's and word list's paths |
| `notices/` | `NOTICE.md`; the licences of CPython and the libraries built into it; KenLM's licences, including its bundled double-conversion and integer_to_string code; and the exact KenLM source the library was built from. On Windows x64 and Apple Silicon also `gpt-neo-125m/` (its MIT licence and model card), `apache-2.0/` and `sentencepiece/` (below), and on Windows x64 `intel/` (the Intel Simplified Software License for the oneMKL code PyTorch links in, Intel's End User License Agreement for Developer Tools for the OpenMP runtime PyTorch loads, and their third-party notices, as Intel ships them in Windows-1252), `apache-2.0/` (for the packages whose wheels ship no licence file) and `sentencepiece/` (the licences of the code compiled into sentencepiece) |

The `neural` entry is optional, so the manifest format stays version 1. A consumer must
set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before importing textslinger and
load the model from its path in the runtime: without them, loading the model makes
transformers look up optional kernels on Hugging Face.

A product that ships the Windows x64 runtime takes on Intel's terms for the code in
PyTorch. The End User License Agreement for Developer Tools (`notices/intel/openmp-LICENSE.txt`)
covers `libiomp5md.dll` and `libiompstubs5md.dll`. Under it, the product's maker:

- distributes them only as part of the product, under a licence agreement that prohibits
  reverse engineering, decompiling or disassembling them (section 2.1.D(1) and (2));
- is alone responsible to its customers for updates, support and liability, does not say
  Intel certifies or guarantees the product, does not use Intel's names or trademarks to
  market it, follows any further restrictions in Intel's redistribution files, and
  indemnifies Intel (section 2.1.D(4));
- makes Intel's limitations of liability binding on its customers (section 7.3);
- keeps Intel's notices in place, and does not offer the files as a hosted service
  (section 3.1);
- takes responsibility for uses where failure could cause injury or death (section 3.3),
  worth weighing for assistive technology;
- complies with export laws (section 12.2);
- may not build an AI application with them where Intel's documentation prohibits it,
  and the application must not violate an internationally recognised human right
  (section 3.5.C).

The Intel Simplified Software License (`notices/intel/mkl-LICENSE.txt`) covers the oneMKL
code. It requires the product's maker to:

- redistribute it unmodified, and reproduce its terms with the software and in the
  product's documentation (Intel's text carries no separate copyright line);
- permit no reverse engineering, decompiling or disassembly of it;
- not use Intel's name to endorse or promote the product;
- take full responsibility for uses where failure may cause injury or death;
- comply with the laws on its use, transfer, import and export.

Rust code compiled into some packages (tokenizers, kernels, safetensors, pydantic_core
and hf_xet) is not yet listed crate by crate; see switchifyapp/switchify-prediction#99.

The Apple Silicon runtime's neural model needs macOS 14, which PyTorch's Apple Silicon
build requires; Switchify PC requires macOS 14 too. Its PyTorch uses LLVM's OpenMP runtime
(`torch/lib/libomp.dylib`), whose licence is in PyTorch's `*.dist-info`, rather than Intel's
code, so the Intel terms above apply only to Windows. The Intel Mac runtime has no neural
model: PyTorch has no Intel Mac build.

Targets: `x86_64-pc-windows-msvc`, `aarch64-apple-darwin` and `x86_64-apple-darwin`.
Switchify PC also runs the Windows x64 runtime on Windows ARM64, using Windows' x64
emulation. Python 3.12 and numpy 2.5 now have ARM64 builds, so a native ARM64
runtime is possible, but it is not built yet. Every
component's macOS deployment target is no newer than macOS 14, the oldest version
Switchify PC supports.

textslinger 0.5.0 requires Python 3.12 or newer and numpy 2.4 or newer. The runtime
uses 3.12 because the KenLM 0.3.0 source ships C++ generated by Cython 0.29.35, which
does not compile against Python 3.13. Moving to 3.13 means regenerating that file with
a newer Cython, so the KenLM notice would no longer describe unmodified source.

## Building

`textslinger/runtime.json` pins every downloaded input: the Python archive for each target,
the package wheels and KenLM source by SHA-256, the KenLM build tools, and the models.
The neural model's packages are pinned by hash in `textslinger/neural-<target>.txt`,
generated from `textslinger/neural.in` with `uv pip compile` (see the file's header).
The converted neural model and the derived word list are pinned by the hash of the
build's output, so a change in the conversion fails the build. The Visual C++ runtime
files come from the build machine's Visual Studio rather than a download; their version
is recorded in `manifest.json` and `notices/NOTICE.md`.
On Windows x64 or macOS, with uv, git, Python 3.10.12 or newer and a C++ compiler
(Visual Studio C++ tools or Xcode command line tools):

```bash
python scripts/package_textslinger.py
```

The script builds KenLM with `MAX_ORDER=12`, which this model needs. KenLM's
optional compression support is turned off, so the build never links a library
that happens to be installed on the build machine. On Windows KenLM links the C++
runtime statically, and the runtime carries the Visual C++ files PyTorch needs, found
with `vswhere` (or named by `SWITCHIFY_MSVC_CRT`), so no Visual C++ Redistributable is
needed. The script assembles the runtime. Before it writes
`artifacts/textslinger/`, it checks:

- the runtime loads the n-gram model and predicts without importing PyTorch;
- on Windows x64 and Apple Silicon, the runtime loads the neural model and predicts with the network
  blocked, and an earlier sentence changes its suggestions;
- every native file depends only on libraries inside the runtime or ones the operating system provides.

The last check reads Windows import tables, or the macOS load commands through
`otool`. It catches dependencies that the build machine happens to satisfy.
Downloads are cached in `target/textslinger/`, and network errors are retried.

The model comes from this repository's [`textslinger-model-2`](https://github.com/switchifyapp/switchify-prediction/releases/tag/textslinger-model-2)
release first, and from OSF if that fails. That release holds an unchanged copy of the
OSF file, published with the TextSlinger authors' permission, so a build does not depend
on OSF being reachable. Whichever source is used must match the pinned size and hash.
The neural model's files and the word unigram model the word list comes from are in the
[`textslinger-model-4`](https://github.com/switchifyapp/switchify-prediction/releases/tag/textslinger-model-4)
release, with Hugging Face (at a fixed revision) and Zenodo as the fallbacks, in the same
way. GPT-Neo's licence is stored in `textslinger/licenses/gpt-neo-125m/`, because its
Hugging Face repository gives it only by name; it ships in `notices/gpt-neo-125m/` with
the model card.
A different model gets a new `textslinger-model-<n>` release; existing ones never change.

The CPython licence texts in `textslinger/licenses/python-build-standalone/` come from
python-build-standalone's full 3.12.16 archives for release 20261110, which carry the
same texts for every target apart from line endings. They are stored here rather than
downloaded, because the full archives are large. Update them when the Python pin changes.

## CI and releases

`.github/workflows/textslinger.yml` runs the packaging unit tests and builds every
target on pull requests and on `main`. The release workflow calls it, so each
draft release carries the three archives and their checksums.
