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

    def test_the_model_comes_from_our_copy_first_and_zenodo_second(self):
        model = self.pins['model']
        self.assertIn('/records/' + model['url'].rsplit('/', 1)[-1] + '/', model['download_urls'][-1])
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


class Notices(unittest.TestCase):
    def test_notices_list_the_model_and_the_cpp_runtime_files(self):
        pins = json.loads(pkg.PINS.read_text())
        for target in TARGETS:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                runtime, licenses = Path(directory, 'runtime'), Path(directory, 'kenlm')
                licenses.mkdir()
                site = runtime / pkg.layout(target)['site']
                touch(site, 'numpy.libs/libopenblas.dll')
                touch(runtime, 'python312.dll')
                bundled = target.endswith('windows-msvc')
                if bundled:
                    for file in (site / 'numpy.libs/msvcp140-ab.dll', runtime / 'vcruntime140.dll'):
                        file.write_bytes(fixed_file_info((14, 40, 33810, 0)))
                pkg.write_notices(pins, runtime, target, licenses)
                notice = (runtime / 'notices/NOTICE.md').read_text()
                for text in (pins['model']['name'], 'CC BY 4.0', 'creativecommons.org/licenses/by/4.0', 'Keith Vertanen'):
                    self.assertIn(text, notice)
                for file in ('Lib/site-packages/numpy.libs/msvcp140-ab.dll', 'vcruntime140.dll'):
                    self.assertEqual(f'`{file}` | 14.40.33810.0' in notice, bundled)
                for other in ('libopenblas.dll', 'python312.dll'):
                    self.assertNotIn(other, notice)

    def test_file_versions_come_from_the_fixed_file_info(self):
        self.assertEqual(pkg.file_version(fixed_file_info((14, 44, 35211, 0))), (14, 44, 35211, 0))
        self.assertIsNone(pkg.file_version(b'no version here'))

    def test_a_package_without_a_licence_text_stops_the_build(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            touch(site, 'a-1.dist-info/LICENSE.txt', 'b-1.dist-info/licenses/sub/LICENSE', 'c-1.dist-info/COPYING')
            pkg.check_licence_files(site)
            # A licenses folder without a licence file in it is no licence.
            touch(site, 'd-1.dist-info/licenses/AUTHORS')
            with self.assertRaisesRegex(SystemExit, 'd-1.dist-info'):
                pkg.check_licence_files(site)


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
        for name in ('smoke_test', 'check_native_dependencies'):
            contexts.enter_context(unittest.mock.patch.object(pkg, name))

    def install_fixture(self, target):
        runtime = self.root / target
        licenses = self.root / 'kenlm'
        touch(licenses, 'LICENSE')
        touch(runtime, pkg.layout(target)['python'], 'model/' + self.pins['model']['name'])
        site = runtime / pkg.layout(target)['site']
        touch(site, 'textslinger-1.dist-info/LICENSE')
        self.install.return_value = pkg.InstalledRuntime(runtime, licenses)
        return site

    def test_intel_mac_missing_licence_stops_before_archiving(self):
        target = 'x86_64-apple-darwin'
        touch(self.install_fixture(target), 'missing-1.dist-info/METADATA')
        with self.assertRaisesRegex(SystemExit, 'missing-1.dist-info'):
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
                self.assertNotIn('neural', manifest)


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
