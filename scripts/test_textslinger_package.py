from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import unittest
import unittest.mock
import zipfile

import package_textslinger as pkg

TARGETS = ['x86_64-pc-windows-msvc', 'aarch64-apple-darwin', 'x86_64-apple-darwin']
NEURAL_TARGETS = ['x86_64-pc-windows-msvc', 'aarch64-apple-darwin']


class Pins(unittest.TestCase):
    def setUp(self):
        self.pins = json.loads(pkg.PINS.read_text())

    def test_every_target_has_python_and_package_pins(self):
        self.assertEqual(sorted(self.pins['python']['targets']), sorted(TARGETS))
        for target, python in self.pins['python']['targets'].items():
            self.assertIn(target, python['url'])
            self.assertIn(self.pins['python']['release'], python['url'])
            self.assertRegex(python['sha256'], r'^[0-9a-f]{64}$')
            lines = pkg.requirements(self.pins, target)
            self.assertEqual([line.split('==')[0] for line in lines], ['numpy', 'textslinger'])
            for line in lines:
                self.assertRegex(line, r'==[^ ]+ --hash=sha256:[0-9a-f]{64}$')

    def test_build_tools_and_sources_are_hash_pinned(self):
        self.assertRegex(self.pins['model']['gzip_sha256'], r'^[0-9a-f]{64}$')
        for line in self.pins['build_tools']:
            self.assertRegex(line, r'^[a-z]+==[0-9.]+( --hash=sha256:[0-9a-f]{64})+$')
        self.assertRegex(self.pins['kenlm']['sha256'], r'^[0-9a-f]{64}$')
        self.assertRegex(self.pins['model']['sha256'], r'^[0-9a-f]{64}$')
        self.assertEqual(self.pins['kenlm']['max_order'], 12)

    def test_the_model_comes_from_our_copy_first_and_osf_second(self):
        model = self.pins['model']
        self.assertEqual(model['download_urls'][-1], model['url'])
        self.assertTrue(model['download_urls'][0].startswith(
            'https://github.com/switchifyapp/switchify-prediction/releases/download/textslinger-model-'))

    def test_model_alphabet_has_no_duplicates(self):
        alphabet = self.pins['model']['alphabet']
        self.assertEqual(len(set(alphabet)), len(alphabet))
        self.assertIn(' ', alphabet)

    def test_unknown_target_has_no_requirements(self):
        with self.assertRaises(SystemExit):
            pkg.requirements(self.pins, 'aarch64-pc-windows-msvc')

    def test_macos_paths_follow_the_pinned_python(self):
        major, minor = self.pins['python']['version'].split('.')[:2]
        self.assertEqual(pkg.PYTHON, f'{major}.{minor}')
        for target, python in self.pins['python']['targets'].items():
            self.assertIn(f"cpython-{self.pins['python']['version']}%2B", python['url'])


class Hosts(unittest.TestCase):
    def test_host_targets(self):
        self.assertEqual(pkg.host_target('Windows', 'AMD64'), 'x86_64-pc-windows-msvc')
        self.assertEqual(pkg.host_target('Darwin', 'arm64'), 'aarch64-apple-darwin')
        self.assertEqual(pkg.host_target('Darwin', 'x86_64'), 'x86_64-apple-darwin')
        with self.assertRaises(SystemExit):
            pkg.host_target('Windows', 'ARM64')
        with self.assertRaises(SystemExit):
            pkg.host_target('Linux', 'x86_64')


def touch(root, *paths):
    for path in paths:
        target = Path(root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('x')


class Clean(unittest.TestCase):
    def test_pytorch_keeps_only_what_importing_it_needs(self):
        for bin_files, kept in ((['torch_shm_manager', 'protoc', 'protoc-3.21.12.0'], ['torch_shm_manager']),
                                (['protoc.exe'], None)):
            with tempfile.TemporaryDirectory() as directory:
                runtime = Path(directory)
                site = runtime / 'site'
                touch(site, 'torch/__init__.py', 'torch/include/c10/x.h', 'torch/share/cmake/x.cmake',
                      'torch/lib/libshm/socket.h', 'torch/lib/libc10.dylib',
                      *(f'torch/bin/{name}' for name in bin_files))
                pkg.clean(runtime, site)
                self.assertFalse((site / 'torch/include').exists())
                self.assertFalse((site / 'torch/share').exists())
                self.assertFalse((site / 'torch/lib/libshm').exists())
                self.assertTrue((site / 'torch/lib/libc10.dylib').is_file())
                # macOS keeps the shared-memory manager; Windows has no torch/bin left.
                if kept:
                    self.assertEqual(sorted(p.name for p in (site / 'torch/bin').iterdir()), kept)
                else:
                    self.assertFalse((site / 'torch/bin').exists())


class Trim(unittest.TestCase):
    def test_windows_keeps_the_interpreter_and_drops_unused_parts(self):
        with tempfile.TemporaryDirectory() as root:
            touch(root, 'python.exe', 'pythonw.exe', 'python310.dll', 'Lib/os.py', 'Lib/test/x.py',
                  'Lib/tkinter/x.py', 'Lib/site-packages/README.txt', 'DLLs/_ctypes.pyd',
                  'DLLs/_tkinter.pyd', 'DLLs/tcl86t.dll', 'DLLs/_testcapi.pyd', 'tcl/x', 'include/x.h')
            pkg.trim(Path(root), 'x86_64-pc-windows-msvc')
            kept = {p.relative_to(root).as_posix() for p in Path(root).rglob('*') if p.is_file()}
            self.assertEqual(kept, {'python.exe', 'python310.dll', 'Lib/os.py', 'DLLs/_ctypes.pyd'})
            self.assertTrue(Path(root, 'Lib/site-packages').is_dir())

    def test_macos_keeps_only_the_real_interpreter(self):
        with tempfile.TemporaryDirectory() as root:
            touch(root, 'bin/python3.12', 'bin/pip3', 'bin/idle3.12', 'lib/libpython3.12.dylib',
                  'lib/libtcl8.6.dylib', 'lib/tcl8.6/init.tcl', 'lib/tcl9.0/init.tcl', 'lib/tk9.0/tk.tcl',
                  'lib/python3.12/os.py', 'lib/python3.12/lib-dynload/_ctypes_test.so',
                  'lib/python3.12/config-3.12-darwin/libpython3.12.a', 'lib/python3.12/test/x.py',
                  'lib/python3.12/lib-dynload/_ctypes.so', 'lib/python3.12/lib-dynload/_tkinter.so',
                  'lib/python3.12/lib-dynload/_testcapi.so', 'share/man/x', 'include/python3.12/x.h')
            if os.name != 'nt':  # Symlinks need privileges on Windows.
                os.symlink('python3.12', Path(root, 'bin/python3'))
            pkg.trim(Path(root), 'aarch64-apple-darwin')
            kept = {p.relative_to(root).as_posix() for p in Path(root).rglob('*') if p.is_file()}
            self.assertEqual(kept, {'bin/python3.12', 'lib/python3.12/os.py',
                                    'lib/python3.12/lib-dynload/_ctypes.so'})


class NativeDependencies(unittest.TestCase):
    def test_windows_allows_shipped_and_system_dlls_only(self):
        present = {'python310.dll', 'vcruntime140.dll', 'libssl-1_1-x64.dll'}
        imports = ['python310.dll', 'vcruntime140.dll', 'kernel32.dll', 'api-ms-win-crt-runtime-l1-1-0.dll',
                   'libssl-1_1-x64.dll', 'msvcp140.dll', 'zlib1.dll']
        self.assertEqual(pkg.disallowed_windows(imports, present), ['msvcp140.dll', 'zlib1.dll'])

    def test_macos_requires_system_paths_or_files_inside_the_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory, 'runtime')
            touch(runtime, 'site/numpy/core/_multiarray.so', 'site/numpy/.dylibs/libopenblas.dylib',
                  'lib/libpython3.12.dylib')
            touch(directory, 'outside/libz.dylib')
            module = runtime / 'site/numpy/core/_multiarray.so'
            dependencies = [
                '/usr/lib/libc++.1.dylib',
                '/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation',
                '@loader_path/../.dylibs/libopenblas.dylib',      # resolves inside
                '@loader_path/../.dylibs/libgfortran.dylib',      # missing
                '@rpath/libpython3.12.dylib',                     # via the second rpath
                '@rpath/libz.dylib',                              # only outside the runtime
                '@executable_path/../lib/libpython3.12.dylib',    # resolves from bin/
                '/usr/local/opt/xz/lib/liblzma.5.dylib',
            ]
            rpaths = ['/usr/local/lib', '@loader_path/../../../lib', str(Path(directory, 'outside'))]
            self.assertEqual(pkg.unresolved_macos(dependencies, rpaths, module, runtime),
                             ['/usr/local/opt/xz/lib/liblzma.5.dylib',
                              '@loader_path/../.dylibs/libgfortran.dylib', '@rpath/libz.dylib'])

    def test_otool_output_gives_load_paths_and_rpaths_for_every_architecture(self):
        output = """x.so (architecture arm64):
Load command 3
          cmd LC_LOAD_DYLIB
      cmdsize 56
         name /usr/lib/libc++.1.dylib (offset 24)
Load command 4
          cmd LC_ID_DYLIB
         name @rpath/x.so (offset 24)
Load command 5
          cmd LC_RPATH
         path @loader_path/../lib (offset 12)
x.so (architecture x86_64):
Load command 3
          cmd LC_LOAD_WEAK_DYLIB
         name @rpath/libz.dylib (offset 24)
Load command 4
          cmd LC_LAZY_LOAD_DYLIB
         name /opt/x/liblazy.dylib (offset 24)
"""
        self.assertEqual(pkg.parse_otool(output),
                         (['/usr/lib/libc++.1.dylib', '@rpath/libz.dylib', '/opt/x/liblazy.dylib'],
                          ['@loader_path/../lib']))

    def test_windows_finds_dlls_only_where_the_loader_searches(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            touch(runtime, 'python310.dll', 'DLLs/libcrypto-1_1-x64.dll', 'DLLs/_ssl.pyd',
                  'Lib/site-packages/numpy.libs/libopenblas.dll', 'Lib/site-packages/numpy/core/_umath.pyd',
                  'Lib/site-packages/x.pyd')
            files = [p for p in runtime.rglob('*') if p.is_file()]
            search = pkg.windows_search_sets(files, runtime)
            ssl = search[runtime / 'DLLs/_ssl.pyd']
            umath = search[runtime / 'Lib/site-packages/numpy/core/_umath.pyd']
            other = search[runtime / 'Lib/site-packages/x.pyd']
            # Its own folder and the interpreter's folder.
            self.assertEqual(pkg.disallowed_windows(['libcrypto-1_1-x64.dll', 'python310.dll'], ssl), [])
            # A wheel's *.libs folder, added with os.add_dll_directory.
            self.assertEqual(pkg.disallowed_windows(['libopenblas.dll', 'python310.dll'], umath), [])
            # DLLs/ is not searched for an extension in site-packages.
            self.assertEqual(pkg.disallowed_windows(['libcrypto-1_1-x64.dll'], other), ['libcrypto-1_1-x64.dll'])

    def test_pytorch_finds_its_lib_folder_and_the_shared_cpp_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            touch(runtime, 'python312.dll', 'msvcp140.dll', 'Lib/site-packages/torch/_C.pyd',
                  'Lib/site-packages/torch/lib/torch_python.dll', 'Lib/site-packages/torch/lib/c10.dll',
                  'Lib/site-packages/other/lib/stray.dll', 'Lib/site-packages/x.pyd')
            files = [p for p in runtime.rglob('*') if p.is_file()]
            search = pkg.windows_search_sets(files, runtime)
            torch = search[runtime / 'Lib/site-packages/torch/_C.pyd']
            self.assertEqual(pkg.disallowed_windows(['torch_python.dll', 'msvcp140.dll', 'pdh.dll'], torch), [])
            # Only PyTorch's own lib folder is added, not any folder named lib.
            other = search[runtime / 'Lib/site-packages/x.pyd']
            self.assertEqual(pkg.disallowed_windows(['stray.dll'], other), ['stray.dll'])

    @unittest.skipUnless(os.name == 'nt', 'reads a Windows executable')
    def test_reads_the_imports_of_a_real_windows_executable(self):
        import sys
        imports = pkg.pe_imports(Path(sys.executable).read_bytes())
        self.assertTrue(any(name.startswith('python3') for name in imports), imports)

    def test_non_pe_files_have_no_imports(self):
        self.assertEqual(pkg.pe_imports(b'not a program'), [])


def fixed_file_info(version):
    """Bytes holding a VS_FIXEDFILEINFO for version, as a PE resource has."""
    import struct
    major, minor, build, revision = version
    return (b'padding' + struct.pack('<IIII', 0xFEEF04BD, 0x10000, (major << 16) | minor, (build << 16) | revision)
            + b'\0' * 36)


class Neural(unittest.TestCase):
    def setUp(self):
        self.pins = json.loads(pkg.PINS.read_text())

    def test_windows_x64_and_apple_silicon_have_a_neural_model(self):
        for target in NEURAL_TARGETS:
            self.assertTrue(pkg.neural_requirements(self.pins, target).is_file(), target)
        # PyTorch has no Intel Mac build.
        self.assertIsNone(pkg.neural_requirements(self.pins, 'x86_64-apple-darwin'))

    def test_the_locks_are_hash_pinned_alike_and_leave_runtime_json_packages_to_them(self):
        import re
        names = {}
        for target in NEURAL_TARGETS:
            lock = pkg.neural_requirements(self.pins, target).read_text()
            entries = re.findall(r'^([a-z0-9_.-]+)==([^ ]+) \\$', lock, re.M)
            self.check_lock(lock, entries)
            names[target] = dict(entries)
        # The same packages and versions, apart from what only Windows needs.
        windows, mac = names['x86_64-pc-windows-msvc'], names['aarch64-apple-darwin']
        self.assertEqual(set(windows) - set(mac), {'colorama'})
        self.assertEqual({name: windows[name] for name in mac}, mac)

    def check_lock(self, lock, entries):
        import re
        names = {name for name, _ in entries}
        # KenLM is built with MAX_ORDER=12; a PyPI wheel from the lock would replace it.
        self.assertFalse(names & (set(self.pins['packages']) | {'kenlm'}))
        for block in re.split(r'\n(?=[a-z])', lock.split('\n', 6)[-1].strip()):
            self.assertRegex(block, r'--hash=sha256:[0-9a-f]{64}')
        inputs = [line for line in (pkg.ROOT / 'textslinger/neural.in').read_text().splitlines()
                  if line and not line.startswith('#')]
        for name in ('textslinger', 'numpy'):
            self.assertIn(f"=={self.pins['packages'][name]['version']}",
                          next(line for line in inputs if line.startswith(name)))
        self.assertIn(f"torch=={dict(entries)['torch']}", inputs)

    def test_the_manifest_and_notices_take_versions_from_the_lock(self):
        for target in NEURAL_TARGETS:
            versions = pkg.locked_versions(pkg.neural_requirements(self.pins, target))
            self.assertTrue({*pkg.NEURAL_VERSIONS, 'sentencepiece'} <= versions.keys(), target)
            self.assertTrue(all(re.fullmatch(r'[0-9][0-9a-z.+]*', version) for version in versions.values()))

    def test_neural_sources_come_from_our_copy_first_and_are_hash_pinned(self):
        neural = self.pins['neural']
        ours = 'https://github.com/switchifyapp/switchify-prediction/releases/download/textslinger-model-'
        model, words = neural['model'], neural['words']
        self.assertTrue(model['download_urls'][0].startswith(ours))
        # Hugging Face at a fixed revision, never a branch that can move.
        self.assertRegex(model['download_urls'][-1],
                         r'^https://huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/\{file\}$')
        self.assertTrue(words['download_urls'][0].startswith(ours))
        self.assertTrue(words['download_urls'][-1].startswith('https://zenodo.org/'))
        self.assertIn('model.safetensors', model['files'])
        self.assertTrue(set(pkg.MODEL_TOKENIZER) | {pkg.MODEL_CARD} <= set(model['files']))
        digests = [pin['sha256'] for pin in model['files'].values()]
        digests += [model['safetensors_sha256'], words['gzip_sha256'], words['sha256']]
        for digest in digests:
            self.assertRegex(digest, r'^[0-9a-f]{64}$')
            self.assertNotEqual(digest, '0' * 64)
        self.assertTrue(pkg.MODEL_LICENSE.is_file())

    def test_each_model_file_comes_from_the_first_source_that_has_it(self):
        with tempfile.TemporaryDirectory() as directory:
            mirror = Path(directory, 'mirror')
            mirror.mkdir()
            (mirror / 'config.json').write_text('{}')
            model = {'name': 'm', 'download_urls': [Path(directory, 'missing').as_uri() + '/{file}',
                                                     mirror.as_uri() + '/{file}'],
                     'files': {'config.json': {'bytes': 2, 'sha256': pkg.sha256(mirror / 'config.json')}}}
            folder = pkg.neural_model_files(model, Path(directory, 'work'), attempts=1, delay=0)
            self.assertEqual((folder / 'config.json').read_text(), '{}')
            model['files']['config.json']['sha256'] = '0' * 64
            (folder / 'config.json').unlink()
            with self.assertRaises(SystemExit):
                pkg.neural_model_files(model, Path(directory, 'work'), attempts=1, delay=0)

    def test_word_list_keeps_likely_spelled_words_in_model_order(self):
        import gzip
        with tempfile.TemporaryDirectory() as directory:
            arpa = Path(directory, 'w.arpa.gz')
            with gzip.open(arpa, 'wt', encoding='utf-8') as file:
                file.write('\\data\\\nngram 1=8\nngram 2=1\n\n\\1-grams:\n-1.6\tI\t-0.3\n-9.0\trare\n'
                           '-2.0\tcan\'t\n-3.0\twell-known\n-2.5\t2day\n-1.0\t<s>\n-1.2\t\'\n-1.3\t\'\'\n'
                           '-2.9\tday\n\n\\2-grams:\n-0.5\tthe day\n\n\\end\\\n')
            out = Path(directory, 'words.tsv')
            self.assertEqual(pkg.derive_words(arpa, out, -7.5), 3)
            self.assertEqual(out.read_text(encoding='utf-8'), "I\t-1.6\ncan't\t-2.0\nday\t-2.9\n")

    def test_a_changed_word_list_stops_the_build(self):
        import gzip
        with tempfile.TemporaryDirectory() as directory:
            arpa = Path(directory, 'words.arpa.gz')
            with gzip.open(arpa, 'wt', encoding='utf-8') as file:
                file.write('\\1-grams:\n-1.6\tI\n')
            words = {'download_urls': [arpa.as_uri()], 'gzip_sha256': pkg.sha256(arpa),
                     'gzip_bytes': arpa.stat().st_size, 'min_log10': -7.5, 'sha256': '0' * 64}
            with self.assertRaises(SystemExit):
                pkg.word_list(words, Path(directory), Path(directory, 'words.tsv'))
            words['sha256'] = pkg.sha256(Path(directory, 'words.tsv'))
            pkg.word_list(words, Path(directory), Path(directory, 'words.tsv'))

    def test_the_newest_visual_studio_runtime_is_chosen(self):
        with tempfile.TemporaryDirectory() as directory:
            for path in ('a/VC/Redist/MSVC/14.44.35112/x64/Microsoft.VC143.CRT/msvcp140.dll',
                         'b/VC/Redist/MSVC/14.50.35717/x64/Microsoft.VC145.CRT/msvcp140.dll',
                         'b/VC/Redist/MSVC/v143/x64/Microsoft.VC143.CRT/msvcp140.dll'):
                touch(directory, path)
            newest = pkg.newest_msvc_runtime([Path(directory, 'a'), Path(directory, 'b')])
            self.assertEqual(newest, Path(directory, 'b/VC/Redist/MSVC/14.50.35717/x64/Microsoft.VC145.CRT'))
            with self.assertRaises(SystemExit):
                pkg.newest_msvc_runtime([Path(directory, 'none')])
            with unittest.mock.patch.dict(os.environ, {'SWITCHIFY_MSVC_CRT': directory}):
                self.assertEqual(pkg.msvc_runtime_folder(), Path(directory))

    def test_file_versions_come_from_the_fixed_file_info(self):
        self.assertEqual(pkg.file_version(fixed_file_info((14, 44, 35211, 0))), (14, 44, 35211, 0))
        self.assertIsNone(pkg.file_version(b'no version here'))

    def test_the_cpp_runtime_is_copied_as_one_set_never_older(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime, crt = Path(directory, 'runtime'), Path(directory, 'crt')
            runtime.mkdir()
            crt.mkdir()
            (runtime / 'vcruntime140.dll').write_bytes(fixed_file_info((14, 40, 0, 0)))
            for name in ('vcruntime140.dll', 'msvcp140.dll'):
                (crt / name).write_bytes(fixed_file_info((14, 44, 0, 0)))
            self.assertEqual(pkg.install_msvc_runtime(runtime, ['vcruntime140.dll', 'msvcp140.dll'], crt),
                             '14.44.0.0')
            self.assertEqual(pkg.file_version((runtime / 'vcruntime140.dll').read_bytes()), (14, 44, 0, 0))
            self.assertTrue((runtime / 'msvcp140.dll').is_file())
            (runtime / 'vcruntime140.dll').write_bytes(fixed_file_info((14, 50, 0, 0)))
            with self.assertRaises(SystemExit):
                pkg.install_msvc_runtime(runtime, ['vcruntime140.dll'], crt)
            with self.assertRaises(SystemExit):
                pkg.install_msvc_runtime(runtime, ['missing.dll'], crt)
            # An unversioned copy cannot replace a versioned one, and every
            # copied file must be the same version.
            (crt / 'vcruntime140.dll').write_bytes(b'no version')
            with self.assertRaises(SystemExit):
                pkg.install_msvc_runtime(runtime, ['vcruntime140.dll'], crt)
            # Nor can an unversioned file with no copy to replace.
            (crt / 'unversioned.dll').write_bytes(b'no version')
            with self.assertRaises(SystemExit):
                pkg.install_msvc_runtime(runtime, ['unversioned.dll'], crt)
            (crt / 'msvcp140.dll').write_bytes(fixed_file_info((14, 50, 0, 0)))
            (crt / 'other.dll').write_bytes(fixed_file_info((14, 51, 0, 0)))
            with self.assertRaises(SystemExit):
                pkg.install_msvc_runtime(runtime, ['msvcp140.dll', 'other.dll'], crt)

    def test_notices_list_the_neural_components_only_where_they_ship(self):
        with tempfile.TemporaryDirectory() as directory:
            card = Path(directory, 'README.md')
            card.write_text('license: mit')
            for neural, expected in ((pkg.NeuralNotices(card, '14.44.35211.0'), True), (None, False)):
                runtime = Path(directory, str(expected))
                licenses = Path(directory, 'kenlm')
                licenses.mkdir(exist_ok=True)
                runtime.mkdir()
                pkg.write_notices(self.pins, runtime, 'x86_64-pc-windows-msvc', licenses, neural)
                notice = (runtime / 'notices/NOTICE.md').read_text()
                for name in ('PyTorch', 'transformers', 'gpt-neo-125m', 'EleutherAI', 'words.tsv',
                             'CC BY 4.0', 'creativecommons.org/licenses/by/4.0', 'Visual C++', '14.44.35211.0',
                             'Intel Simplified Software License', 'libiomp5md.dll', 'libiompstubs5md.dll',
                             'kernels, sentencepiece, tokenizers', 'darts-clone', 'protobuf (BSD-3-Clause)',
                             'utf8_range (MIT)', 'FlatBuffers', 'pybind11'):
                    self.assertEqual(name in notice, expected, name)
                # The model's licence and card, Intel's licences and the
                # Apache licence ship beside the notice.
                notices = runtime / 'notices'
                for path in ('gpt-neo-125m/LICENSE', 'gpt-neo-125m/README.md', 'intel/mkl-LICENSE.txt',
                             'intel/openmp-LICENSE.txt', 'intel/openmp-third-party-programs.txt',
                             'apache-2.0/LICENSE-2.0.txt', 'sentencepiece/protobuf-LICENSE',
                             'sentencepiece/darts_clone-LICENSE', 'sentencepiece/rapidhash-NOTICE',
                             'sentencepiece/utf8_range-LICENSE', 'sentencepiece/flatbuffers-LICENSE',
                             'sentencepiece/pybind11-LICENSE'):
                    self.assertEqual((notices / path).is_file(), expected, path)

    def test_apple_silicon_notices_have_the_model_but_no_intel_or_microsoft_parts(self):
        with tempfile.TemporaryDirectory() as directory:
            card = Path(directory, 'README.md')
            card.write_text('license: mit')
            runtime, licenses = Path(directory, 'runtime'), Path(directory, 'kenlm')
            runtime.mkdir()
            licenses.mkdir()
            pkg.write_notices(self.pins, runtime, 'aarch64-apple-darwin', licenses, pkg.NeuralNotices(card))
            notice = (runtime / 'notices/NOTICE.md').read_text()
            for name in ('PyTorch', 'libomp.dylib', 'llvm-openmp', 'gpt-neo-125m', 'words.tsv',
                         'kernels, sentencepiece, tokenizers', 'darts-clone'):
                self.assertIn(name, notice)
            for name in ('Intel', 'Visual C++', 'libiomp5md.dll'):
                self.assertNotIn(name, notice)
            notices = runtime / 'notices'
            self.assertFalse((notices / 'intel').exists())
            for path in ('gpt-neo-125m/LICENSE', 'apache-2.0/LICENSE-2.0.txt', 'sentencepiece/protobuf-LICENSE'):
                self.assertTrue((notices / path).is_file(), path)

    def test_non_neural_packages_need_their_own_licences(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            touch(site, 'textslinger-1.dist-info/METADATA')
            with self.assertRaisesRegex(SystemExit, 'textslinger-1.dist-info has no licence text'):
                pkg.check_licence_files(site, {})
            touch(site, 'textslinger-1.dist-info/LICENSE')
            pkg.check_licence_files(site, {})

    def test_a_package_without_a_licence_text_stops_the_build(self):
        def metadata(*lines):
            return 'Metadata-Version: 2.1\nName: x\n' + '\n'.join(lines) + '\n\nLicense: GPL in the body\n'

        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            touch(site, 'a-1.dist-info/LICENSE.txt', 'b-1.dist-info/licenses/sub/LICENSE', 'c-1.dist-info/COPYING')

            def package(name, *headers):
                (site / f'{name}.dist-info').mkdir(exist_ok=True)
                (site / f'{name}.dist-info/METADATA').write_text(metadata(*headers))

            package('tokenizers-0.23.3', 'Classifier: License :: OSI Approved :: Apache Software License')
            package('kernels-1', 'License: Apache-2.0')
            package('huggingface_hub-1', 'License-Expression: Apache-2.0', 'Classifier: License :: Other')
            in_notices = {'tokenizers': 'Apache-2.0', 'kernels': 'Apache-2.0', 'huggingface-hub': 'Apache-2.0'}
            # Names are matched in their normalised form; a License-Expression
            # outranks the classifiers.
            pkg.check_licence_files(site, in_notices)

            def stops(notices, problem):
                with self.assertRaises(SystemExit) as stopped:
                    pkg.check_licence_files(site, notices)
                self.assertIn(problem, str(stopped.exception))

            stops({'tokenizers': 'Apache-2.0', 'huggingface_hub': 'Apache-2.0'}, 'kernels-1.dist-info')
            stops({**in_notices, 'gone': 'Apache-2.0'}, 'gone is not installed')
            for headers in (('License-Expression: MIT',), ('License-Expression: Apache-2.0 AND GPL-3.0-only',),
                            ('License: Apache-2.0\n        AND GPL-3.0-only',), ('license-expression: MIT',),
                            ('License: Apache-2.0', 'Classifier: License :: OSI Approved :: MIT License'), ()):
                package('kernels-1', *headers)
                stops(in_notices, 'kernels does not declare exactly Apache-2.0')
            # A malformed line would hide the MIT classifier after it.
            package('kernels-1', 'License: Apache-2.0', 'not a header',
                    'Classifier: License :: OSI Approved :: MIT License')
            stops(in_notices, 'kernels-1.dist-info/METADATA could not be read')
            package('kernels-1', 'License: Apache-2.0')
            # An exempt package that starts shipping its licence is exempt no more.
            touch(site, 'kernels-1.dist-info/licenses/LICENSE')
            stops(in_notices, 'kernels now ships a licence text')
            # A licenses folder without a licence file in it is no licence.
            touch(site, 'd-1.dist-info/licenses/AUTHORS')
            stops({'tokenizers': 'Apache-2.0', 'huggingface_hub': 'Apache-2.0'}, 'd-1.dist-info has no licence text')
        # Every licence the notices carry has its text there.
        self.assertTrue((pkg.ROOT / 'textslinger/licenses/apache-2.0/LICENSE-2.0.txt').is_file())
        self.assertLessEqual(set(self.pins['neural']['licences_in_notices'].values()), set(pkg.LICENCE_SPELLINGS))

    def test_bundled_cpp_runtime_files_are_listed_with_their_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            for path, version in (('numpy.libs/msvcp140-ab.dll', (14, 40, 33810, 0)),
                                  ('sentencepiece.libs/vcomp140-cd.dll', (14, 51, 36231, 0))):
                (site / path).parent.mkdir(exist_ok=True)
                (site / path).write_bytes(fixed_file_info(version))
            touch(site, 'numpy.libs/libopenblas.dll', 'torch/lib/msvcp140.dll')
            self.assertEqual(pkg.bundled_msvc(site), [('numpy.libs/msvcp140-ab.dll', '14.40.33810.0'),
                                                      ('sentencepiece.libs/vcomp140-cd.dll', '14.51.36231.0')])

    def test_the_model_is_converted_its_tokenizer_copied_and_its_weights_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            work, destination = Path(directory, 'work'), Path(directory, 'model')
            source = work / 'neural-source-m'
            touch(source, *pkg.MODEL_TOKENIZER)
            destination.mkdir()
            (destination / 'stale.bin').write_text('old')

            def convert(python, script, folder, target, env):
                self.assertEqual((env['HF_HUB_OFFLINE'], env['TRANSFORMERS_OFFLINE']), ('1', '1'))
                Path(target).mkdir()
                Path(target, 'model.safetensors').write_text('weights')

            model = {'name': 'm', 'files': {}, 'download_urls': [],
                     'safetensors_sha256': hashlib.sha256(b'weights').hexdigest()}
            with unittest.mock.patch.object(pkg, 'run_script', convert):
                pkg.neural_model(model, work, destination, 'python')
                self.assertEqual(sorted(p.name for p in destination.iterdir()),
                                 sorted([*pkg.MODEL_TOKENIZER, 'model.safetensors']))
                model['safetensors_sha256'] = '0' * 64
                with self.assertRaises(SystemExit):
                    pkg.neural_model(model, work, destination, 'python')


class Record(unittest.TestCase):
    def test_removed_files_leave_record_and_quoted_paths_survive(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            touch(site, 'kenlm.pyd', 'a,b.py', 'kenlm-0.2.0.dist-info/RECORD')
            record = site / 'kenlm-0.2.0.dist-info/RECORD'
            record.write_text('kenlm.pyd,sha256=x,1\n"a,b.py",sha256=y,2\nkenlm.dll,sha256=z,3\n'
                              '../../bin/f2py,sha256=w,4\nkenlm-0.2.0.dist-info/RECORD,,\n')
            pkg.prune_record(record, site)
            self.assertEqual(record.read_text(),
                             'kenlm.pyd,sha256=x,1\n"a,b.py",sha256=y,2\nkenlm-0.2.0.dist-info/RECORD,,\n')


class ModelDownload(unittest.TestCase):
    def model(self, payload, **overrides):
        import gzip, hashlib
        compressed = gzip.compress(payload)
        model = {'name': 'm.kenlm', 'gzip_bytes': len(compressed),
                 'gzip_sha256': hashlib.sha256(compressed).hexdigest(),
                 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
        model.update(overrides)
        return compressed, model

    def fetch(self, compressed, model, sources=None):
        """Fetch through file:// URLs; `sources` maps a name to bytes, or None for missing."""
        with tempfile.TemporaryDirectory() as directory:
            urls = []
            for name, data in (sources or {'source.gz': compressed}).items():
                path = Path(directory, name)
                if data is not None:
                    path.write_bytes(data)
                urls.append(path.as_uri())
            model['download_urls'] = urls
            work = Path(directory, 'work')
            work.mkdir()
            destination = Path(directory, 'out.kenlm')
            pkg.fetch_model(model, work, destination, attempts=2, delay=0)
            return destination.read_bytes()

    def test_an_unreachable_first_source_falls_back_to_the_next(self):
        compressed, model = self.model(b'model bytes')
        self.assertEqual(self.fetch(compressed, model, {'mirror.gz': None, 'osf.gz': compressed}),
                         b'model bytes')

    def test_a_tampered_first_source_falls_back_to_the_next(self):
        compressed, model = self.model(b'model bytes')
        self.assertEqual(self.fetch(compressed, model, {'mirror.gz': b'tampered', 'osf.gz': compressed}),
                         b'model bytes')

    def fake_urlopen(self, responses):
        """urlopen replacement: each call pops the next response for its URL.

        A response is bytes to serve, or an exception raised partway through.
        """
        import contextlib, io

        class Cut:
            def __init__(self, error):
                self.error, self.sent = error, False

            def read(self, _):
                if not self.sent:
                    self.sent = True
                    return b'partial'
                raise self.error

        @contextlib.contextmanager
        def urlopen(url, timeout=None):
            response = responses[url].pop(0)
            yield io.BytesIO(response) if isinstance(response, bytes) else Cut(response)
        return urlopen

    def download_with(self, responses, digest, size):
        from unittest import mock
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(pkg.urllib.request, 'urlopen', self.fake_urlopen(responses)):
            path = Path(directory, 'file')
            pkg.download(list(responses), path, digest, size, attempts=2, delay=0)
            return path.read_bytes()

    def test_a_stream_cut_off_mid_way_is_retried_then_falls_back(self):
        import hashlib, http.client
        data = b'model bytes'
        cut = http.client.IncompleteRead(b'partial', 100)
        responses = {'https://mirror/m.gz': [cut, cut], 'https://osf/m.gz': [data]}
        self.assertEqual(self.download_with(responses, hashlib.sha256(data).hexdigest(), len(data)), data)
        self.assertEqual(responses['https://mirror/m.gz'], [])  # both attempts used

    def test_wrong_bytes_are_not_retried_and_fall_back(self):
        import hashlib
        data = b'model bytes'
        digest = hashlib.sha256(data).hexdigest()
        for wrong in (b'X' * len(data), data + b'extra'):  # same size wrong hash; oversized
            # One mirror response only: a retry would pop from an empty list and error.
            responses = {'https://mirror/m.gz': [wrong], 'https://osf/m.gz': [data]}
            self.assertEqual(self.download_with(responses, digest, len(data)), data)
            self.assertEqual(responses['https://mirror/m.gz'], [])

    def test_a_download_that_ends_early_is_retried(self):
        import hashlib
        data = b'model bytes'
        responses = {'https://mirror/m.gz': [data[:4], data]}
        self.assertEqual(self.download_with(responses, hashlib.sha256(data).hexdigest(), len(data)), data)

    def test_every_source_failing_stops_the_build(self):
        compressed, model = self.model(b'model bytes')
        with self.assertRaises(SystemExit):
            self.fetch(compressed, model, {'mirror.gz': None, 'osf.gz': b'tampered'})

    def test_cached_download_requires_the_pinned_size_even_when_the_hash_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            cached = Path(directory, 'cached')
            cached.write_bytes(b'abc')
            source = Path(directory, 'source')
            source.write_bytes(cached.read_bytes())
            digest = pkg.sha256(cached)
            with self.assertRaisesRegex(SystemExit, 'larger than pinned'):
                pkg.download(source.as_uri(), cached, digest, size=2)
            source.unlink()
            self.assertEqual(pkg.download(source.as_uri(), cached, digest, size=3, attempts=1), cached)

    def test_short_model_is_rejected_with_or_without_a_cache(self):
        compressed, model = self.model(b'abc', bytes=4)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / 'source.gz'
            source.write_bytes(compressed)
            model['download_urls'] = [source.as_uri()]
            for cached in (False, True):
                if cached:
                    (work / model['name']).write_bytes(b'abc')
                with self.subTest(cached=cached), self.assertRaisesRegex(SystemExit, 'pinned size'):
                    pkg.fetch_model(model, work, work / 'out')
                self.assertFalse((work / 'out').exists())

    def test_a_verified_model_is_written(self):
        compressed, model = self.model(b'model bytes')
        self.assertEqual(self.fetch(compressed, model), b'model bytes')

    def test_a_changed_download_is_rejected_before_decompressing(self):
        compressed, model = self.model(b'model bytes', gzip_sha256='0' * 64)
        with self.assertRaises(SystemExit):
            self.fetch(compressed, model)

    def test_a_model_larger_than_pinned_is_rejected(self):
        compressed, model = self.model(b'x' * 4096, bytes=100)
        with self.assertRaises(SystemExit):
            self.fetch(compressed, model)


class RuntimeContract(unittest.TestCase):
    def setUp(self):
        self.pins = json.loads(pkg.PINS.read_text())
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        self.root = Path(contexts.enter_context(tempfile.TemporaryDirectory()))
        self.output = self.root / 'out'
        self.install = contexts.enter_context(unittest.mock.patch.object(pkg, 'install_runtime'))
        for name in ('smoke_test', 'neural_smoke_test', 'check_native_dependencies'):
            contexts.enter_context(unittest.mock.patch.object(pkg, name))

    def install_fixture(self, target):
        runtime = self.root / target
        licenses = self.root / 'kenlm'
        touch(licenses, 'LICENSE')
        touch(runtime, pkg.layout(target)['python'], 'model/' + self.pins['model']['name'])
        site = runtime / pkg.layout(target)['site']
        touch(site, 'textslinger-1.dist-info/LICENSE')
        neural = None
        if target in NEURAL_TARGETS:
            for name, licence in self.pins['neural']['licences_in_notices'].items():
                info = site / f'{name}-1.dist-info'
                info.mkdir()
                (info / 'METADATA').write_text(f'License-Expression: {licence}\n')
            touch(self.root, pkg.MODEL_CARD)
            touch(runtime, 'model/neural/model.safetensors', 'model/words.tsv')
            neural = pkg.NeuralRuntime({'model': 'model/neural', 'words': 'model/words.tsv'},
                                       {'torch': 'test-version'}, pkg.NeuralNotices(self.root / pkg.MODEL_CARD))
        self.install.return_value = pkg.InstalledRuntime(runtime, licenses, neural)
        return site

    def test_intel_mac_missing_licence_stops_before_archiving(self):
        target = 'x86_64-apple-darwin'
        touch(self.install_fixture(target), 'missing-1.dist-info/METADATA')
        with self.assertRaisesRegex(SystemExit, 'missing-1.dist-info has no licence text'):
            pkg.package(self.output, self.root, target=target)
        self.assertFalse(list(self.output.iterdir()))

    def test_switchify_pc_archive_contract(self):
        for target in TARGETS:
            with self.subTest(target=target):
                self.install_fixture(target)
                archive = pkg.package(self.output, self.root, target=target)
                name = f'textslinger-runtime-{target}.zip'
                self.assertEqual(archive, self.output / name)
                checksum = (self.output / f'{name}.sha256').read_text()
                self.assertEqual(checksum, f'{hashlib.sha256(archive.read_bytes()).hexdigest()}  {name}\n')
                with zipfile.ZipFile(archive) as bundle:
                    files = bundle.namelist()
                    manifest = json.loads(bundle.read('manifest.json'))
                self.assertIn('notices/NOTICE.md', files)
                self.assertEqual(manifest['format_version'], 1)
                self.assertEqual(manifest['target'], target)
                self.assertIn(manifest['python'], files)
                self.assertIn(manifest['model'], files)
                self.assertEqual(manifest['model_alphabet'], self.pins['model']['alphabet'])
                versions = manifest['versions']
                for name in ('python', 'kenlm'):
                    self.assertEqual(versions[name], self.pins[name]['version'])
                for name in ('textslinger', 'numpy'):
                    self.assertEqual(versions[name], self.pins['packages'][name]['version'])
                if target in NEURAL_TARGETS:
                    self.assertEqual(versions['torch'], 'test-version')
                    self.assertIn(manifest['neural']['model'] + '/model.safetensors', files)
                    self.assertIn(manifest['neural']['words'], files)
                else:
                    self.assertNotIn('neural', manifest)
                    self.assertNotIn('torch', versions)


class Zip(unittest.TestCase):
    def test_archive_is_deterministic_and_keeps_executables(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory, 'runtime')
            touch(runtime, 'bin/python3.12', 'lib/python3.12/os.py')
            os.chmod(runtime / 'bin/python3.12', 0o755)
            os.chmod(runtime / 'lib/python3.12/os.py', 0o644)
            first, second = Path(directory, 'a.zip'), Path(directory, 'b.zip')
            pkg.write_zip(runtime, first)
            pkg.write_zip(runtime, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as zf:
                self.assertEqual(zf.namelist(), ['bin/python3.12', 'lib/python3.12/os.py'])
                modes = {i.filename: (i.external_attr >> 16) for i in zf.infolist()}
            self.assertTrue(stat.S_ISREG(modes['bin/python3.12']))
            if os.name != 'nt':
                self.assertEqual(modes['bin/python3.12'] & 0o777, 0o755)
                self.assertEqual(modes['lib/python3.12/os.py'] & 0o777, 0o644)


if __name__ == '__main__':
    unittest.main()
