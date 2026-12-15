set shell := ["bash", "-cu"]
set windows-shell := ["bash", "-cu"]
set dotenv-path := "native/.env"
set unstable := true   # for the [parallel] attribute on clean-all

native_build := env_var_or_default('POLYREGION_NATIVE_BUILD', '')
arch         := env_var_or_default('POLYREGION_ARCH', env_var_or_default('ARCH', if os() == "windows" { arch() } else { `uname -m` }))
build_type   := env_var_or_default('BUILD_TYPE', 'Release')
container    := env_var_or_default('CONTAINER', 'podman')
sbt          := 'bash ./sbtx -no-colors'

# `just --set dylib OFF build-llvm` builds a static dist (no libLLVM.so / libMLIR.so / libclang-cpp.so).
dylib := env_var_or_default('POLYREGION_LLVM_DYLIB', 'ON')
export POLYREGION_LLVM_DYLIB := dylib

# Dist-name infix: Windows always stages static (build.cmake forces it); elsewhere follows the LLVM dylib build.
lib_kind := if os() == "windows" { "static" } else if dylib == "ON" { "dylib" } else { "static" }

# Platform DSO suffix, executable suffix, and the loader variable a staged dist needs on PATH-like env.
dso     := if os() == "macos" { "dylib" } else if os() == "windows" { "dll" } else { "so" }
exe     := if os() == "windows" { ".exe" } else { "" }
libvar  := if os() == "macos" { "DYLD_FALLBACK_LIBRARY_PATH" } else if os() == "windows" { "PATH" } else { "LD_LIBRARY_PATH" }
libprev := "${" + libvar + ":-}"

dist_dir := justfile_directory() / "native" / "out" / "polyregion-" + build_type + "-" + arch + "-" + lib_kind + "-dist"

# Repo root with forward slashes - justfile_directory() yields backslashes on Windows that bash recipes mangle.
repo := replace(justfile_directory(), "\\", "/")
msvc_pin := trim(read(repo + "/native/msvc-toolset"))

local_vcpkg := justfile_directory() / "vcpkg"
export VCPKG_ROOT := if path_exists(local_vcpkg) == "true" { local_vcpkg } else { env_var_or_default('RUNVCPKG_VCPKG_ROOT', env_var_or_default('VCPKG_ROOT', local_vcpkg)) }

msvc_reenter := '''
if [ "${OS:-}" = "Windows_NT" ] && [ -z "${VSCMD_VER:-}" ] && [ -z "${POLYREGION_NO_MSVC_AUTOLOAD:-}" ]; then
    _vsw="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
    _inst=$([ -x "$_vsw" ] && "$_vsw" -latest -products '*' -property installationPath | tr -d '\r' || true)
    if [ -n "$_inst" ] && [ -f "$_inst/Common7/Tools/VsDevCmd.bat" ]; then
        _arch=amd64; case "$(uname -m)" in aarch64|arm64) _arch=arm64;; esac
        _pin=''' + msvc_pin + '''
        _bat=$(mktemp --suffix=.bat)
        printf '@echo off\r\ncall "%s" -arch=%s -host_arch=%s -no_logo -vcvars_ver=%s >nul\r\necho %%VCToolsVersion%%| findstr /b /c:"%s." >nul || (echo VCToolsVersion %%VCToolsVersion%% is not %s & exit /b 1)\r\n"%s" "%s"\r\nexit /b %%errorlevel%%\r\n' \
            "$(cygpath -w "$_inst/Common7/Tools/VsDevCmd.bat")" "$_arch" "$_arch" "$_pin" "$_pin" "$_pin" "$(cygpath -w "$(command -v bash)")" "$(cygpath -w "$0")" > "$_bat"
        _rc=0; cmd //c "$(cygpath -w "$_bat")" || _rc=$?
        rm -f "$_bat"; exit $_rc
    fi
fi
'''

core_guard := '''
case "$(cat /proc/sys/kernel/core_pattern 2>/dev/null)" in /*|\|*) ;; *) ulimit -c 0 ;; esac
'''

# Shared vcpkg install root so `just build-vcpkg-deps` and `just configure` agree on a location.
export VCPKG_INSTALLED_DIR := env_var_or_default('VCPKG_INSTALLED_DIR', justfile_directory() / "native" / ".vcpkg" / "vcpkg_installed")

actionlint_version  := '1.7.12'
clang_format_version := '20.1.0'
# See https://github.com/muttleyxd/clang-tools-static-binaries/releases
clang_format_release := 'master-796e77c'

# CI sets SYSROOT_PATH; locally defaults to sysroot/out/{arch}.
sysroot_path := env_var_or_default('SYSROOT_PATH', justfile_directory() / "sysroot" / "out" / arch)

# Top-level directories whose C/C++ sources are subject to clang-format and check-header.
cxx_roots := 'native polystl polydco frontend emulators'

# === Default ===

# List all recipes.
default: install-git-hooks
    @just --list

# Point git at .githooks/ for this clone (idempotent; runs on first `just`).
install-git-hooks:
    #!/usr/bin/env bash
    set -euo pipefail
    git rev-parse --git-dir >/dev/null 2>&1 || exit 0
    current=$(git config --local --default '' core.hooksPath)
    [ "$current" = ".githooks" ] && exit 0
    git config --local core.hooksPath .githooks
    echo "git hooks: pointed at .githooks/"

# Print the resolved build settings.
env:
    #!/usr/bin/env bash
    set -uo pipefail
    note() { [ -d "$1" ] || printf ' (missing)'; }
    printf '%-12s = %s\n' arch         '{{ arch }}'
    printf '%-12s = %s\n' build_type   '{{ build_type }}'
    printf '%-12s = %s\n' dylib        '{{ dylib }}'
    printf '%-12s = %s%s\n' sysroot_path '{{ sysroot_path }}' "$(note '{{ sysroot_path }}')"
    printf '%-12s = %s%s\n' vcpkg_root   "${VCPKG_ROOT:-(unset)}" "$(note "${VCPKG_ROOT:-/}")"
    printf '%-12s = %s\n' vcpkg_commit "${VCPKG_COMMIT:-(unset)}"
    printf '%-12s = %s\n' java_home    "${JAVA_HOME:-(unset)}"

# === Format ===

# clang-format + scalafmt, in place, in parallel.
format:       (_format "format"       "scalafmtAll"      "scalafmtSbt")

# clang-format + scalafmt, dry-run, in parallel; non-zero exit on diff.
check-format: check-header check-names (_format "format-check" "scalafmtCheckAll" "scalafmtSbtCheck")

_format mode sbt_task_a sbt_task_b:
    #!/usr/bin/env bash
    # XXX no `-e`; we collect both native + sbt rc's after `wait` and report jointly.
    set -uo pipefail
    CF="$(just _clang-format)"
    case "{{ mode }}" in
        format)       cf_args=(--style=file -i) ;;
        format-check) cf_args=(--style=file --dry-run --Werror) ;;
        *) echo "unknown format mode: {{ mode }}" >&2; exit 2 ;;
    esac
    echo "Native:  clang-format {{ mode }} via $CF"
    specs=(); for d in {{ cxx_roots }}; do for e in cpp cc cu h hpp; do specs+=("$d/*.$e"); done; done
    git ls-files -z --cached --others --exclude-standard -- "${specs[@]}" \
        | while IFS= read -r -d '' path; do [ -f "$path" ] && printf '%s\0' "$path"; done \
        | grep -zvE '^native/(polyinvoke/thirdparty/|polyinvoke/test/kernels/generated_|polyc/generated/|polyc/include/polyregion/polypass\.h$)' \
        | xargs -0 -r -P "$(nproc 2>/dev/null || echo 4)" -n 32 "$CF" "${cf_args[@]}" &
    pid_n=$!
    if [ -f frontend/sbtx ]; then
        echo "Scala:   sbt {{ sbt_task_a }} ; {{ sbt_task_b }}"
        (cd frontend && {{ sbt }} '{{ sbt_task_a }} ; {{ sbt_task_b }}') &
        pid_s=$!
    else
        echo "frontend/sbtx not found - skipping Scala format" >&2
        pid_s=
    fi
    wait $pid_n; rc_n=$?
    rc_s=0
    [ -n "$pid_s" ] && { wait $pid_s; rc_s=$?; }
    if [ "$rc_n" -ne 0 ] || [ "$rc_s" -ne 0 ]; then
        echo "{{ mode }} failed (native=$rc_n frontend=$rc_s)" >&2
        exit 1
    fi

# === Codegen ===

# Regenerate Scala-derived C++/JNI sources, then clang-format the output.
codegen:       _codegen-sbt _codegen-format

# codegen + git diff against committed state, fails if regenerated sources drift.
check-codegen: check-header codegen _codegen-diff

# Regen test/kernels/generated_*.hpp; needs `just build-llvm` plus spirv-link and glslangValidator on PATH.
codegen-kernels:
    #!/usr/bin/env bash
    set -euo pipefail
    BUILD=$(just _native-build)
    [ -z "$BUILD" ] && { echo "no configured native build dir; run 'just configure' first" >&2; exit 1; }
    cmake --build "$BUILD" --target polyinvoke-regen-kernels

_codegen-sbt:
    cd frontend && {{ sbt }} -batch -J-Dsbt.server.autostart=false 'codegen/genCodegen'

# Validate the interface code generators for C++, Fortran and Scala.
test-bindgen:
    cd frontend && {{ sbt }} 'bindgen/testFull'

_codegen-format:
    find native/polyast/generated native/bindings/jvm/generated native/common/generated polystl/include/polyregion \
        -type f \( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) -print0 \
        | xargs -0 -r "$(just _clang-format)" -i

_codegen-diff:
    #!/usr/bin/env bash
    set -euo pipefail
    # `git diff` does not report newly generated, untracked outputs.
    untracked=$(git ls-files --others --exclude-standard -- native/polyast/generated native/bindings/jvm/generated native/common/generated native/polyc/generated native/polyc/include/polyregion/polypass.h frontend/compiler/src/main/scala/polyregion/scalalang/generated/PolyASTWireSchema.scala frontend/binding-jvm/src/main/java/polyregion/jvm polystl/include/polyregion frontend/runtime-java/src/main/java/polyregion/Offload.java frontend/runtime-java/src/test/java/polyregion/OffloadCompileTest.java frontend/runtime-scala/src/main/scala/polyregion/offload.scala frontend/runtime-scala/src/test/scala/polyregion/OffloadCompileTest.scala)
    [ -z "$untracked" ] || { echo "untracked generated files:" >&2; echo "$untracked" >&2; exit 1; }
    git diff --exit-code -- native/polyast/generated native/bindings/jvm/generated native/common/generated native/polyc/generated native/polyc/include/polyregion/polypass.h frontend/compiler/src/main/scala/polyregion/scalalang/generated/PolyASTWireSchema.scala frontend/binding-jvm/src/main/java/polyregion/jvm polystl/include/polyregion frontend/runtime-java/src/main/java/polyregion/Offload.java frontend/runtime-java/src/test/java/polyregion/OffloadCompileTest.java frontend/runtime-scala/src/main/scala/polyregion/offload.scala frontend/runtime-scala/src/test/scala/polyregion/OffloadCompileTest.scala

# === Pass bundles ===

# Build the Scala.js pass bundle (closure-compiled) and stage at native/polyc/polypass.js.
build-pass-js:
    cd frontend && {{ sbt }} 'passJS/exportPassBundle'

# Build the Scala Native pass DSO -> native/polyc/libpolypass.{so,dylib,dll} (sysroot propagated to clang).
_pass-bundle:
    #!/usr/bin/env bash
    set -euo pipefail
    [ "${POLYC_PASS_BUNDLE:-dso}" = js ] || just build-pass-native

build-pass-native:
    #!/usr/bin/env bash
    set -euo pipefail
    {{ msvc_reenter }}
    if [ -d "{{ sysroot_path }}" ]; then export CMAKE_SYSROOT="{{ sysroot_path }}"; fi
    # Point Scala Native's clang at the plain LLVM build when LLVM_BIN isn't already set; prefer this over a
    # staged polyregion dist, whose bin/lld-link.exe is polyld-link and injects device-kernel LTO passes that
    # don't belong on this unrelated DSO.
    if [ -z "${LLVM_BIN:-}" ]; then
        shopt -s nullglob
        for pat in "{{ justfile_directory() }}"/native/out/llvm-{{ build_type }}-* \
                   "{{ justfile_directory() }}"/native/out/polyregion-{{ build_type }}-*-dist; do
            for d in $pat; do
                if [ -x "$d/bin/clang" ] || [ -x "$d/bin/clang.exe" ]; then export LLVM_BIN="$d/bin"; break 2; fi
            done
        done
    fi
    cd frontend && {{ sbt }} 'passNative/exportPassDso'

# Publish the JVM SDK artefacts (ast, bindgen) as a Maven repository at native/out/maven.
build-jvm-sdk:
    cd frontend && {{ sbt }} exportMavenRepo

# === Lint ===

# Validate .github/workflows/*.yaml against actionlint; auto-fetches the binary on first run.
check-ci:
    #!/usr/bin/env bash
    set -euo pipefail
    "$(just _actionlint)" -color .github/workflows/*.yaml

# Forbid <filesystem|regex|codecvt|iostream|sstream|ostream|iomanip> in tracked C/C++ sources (use LLVM sys::/fmt).
check-header:
    #!/usr/bin/env bash
    set -u
    pat='^[[:space:]]*#[[:space:]]*include[[:space:]]*<(filesystem|regex|codecvt|iostream|sstream|ostream|iomanip)>'
    specs=(); for d in {{ cxx_roots }}; do for e in cpp cc cu h hpp h.in hpp.in; do specs+=("$d/*.$e"); done; done
    hits=$(git ls-files -z -- "${specs[@]}" \
        ':(exclude)native/polycpp/test/check_host_iostream.cpp' \
        ':(exclude)native/polycpp/test/check_try_catch_std_exceptions.cpp' \
        ':(exclude)native/polycpp/test/check_try_catch_unsupported.cpp' | xargs -0 grep -nE "$pat" 2>/dev/null)
    [ -z "$hits" ] || { echo "banned headers (use fmt/LLVM alternatives):"; echo "$hits"; exit 1; }

# Forbid vague words in names, comments and file names; matches whole words and CamelCase or snake_case parts.
check-names:
    #!/usr/bin/env bash
    set -uo pipefail
    words="probe plan contract census seam spine envelope handoff evidence ratchet yardstick tripwire guardrail backstop helper"
    pat=""
    for w in $words; do
        cap="$(printf '%s' "${w:0:1}" | tr '[:lower:]' '[:upper:]')${w:1}"
        pat+="|(?<![A-Za-z])${w}s?(?![a-z])|${cap}s?(?![a-z])|(?<![A-Za-z])$(printf '%s' "$w" | tr '[:lower:]' '[:upper:]')S?(?![A-Za-z])"
    done
    # arm alone is the architecture
    pat="${pat#|}|(?<![A-Za-z])arms(?![a-z])|(?<![A-Za-z])arm(?=[A-Z])|(?<![A-Z])Arms?(?![a-z0-9])|\\b(the|this|that|each|no|its|selected|null) arm\\b"
    # the patches, vendored trees and sbt launchers are not our text
    specs=(. ':(exclude,glob)**/thirdparty/**' ':(exclude,glob)**/*.patch' ':(exclude,glob)**/sbtx' ':(exclude)justfile')
    hits=$(git grep --untracked -InP "$pat" -- "${specs[@]}"; git ls-files --cached --others --exclude-standard -- "${specs[@]}" | grep -P "$pat")
    # third-party text we have to spell as is
    hits=$(grep -vE 'CMakePackageConfigHelpers|Kernel run-time information helpers' <<<"$hits")
    [ -z "$hits" ] || { echo "vague names (say what the thing is or does; words: $words):"; echo "$hits" | cut -c1-200; exit 1; }

_actionlint:
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{ os() }}" in linux|macos) ext=tar.gz ;; windows) ext=zip ;; *) echo "unsupported OS: {{ os() }}" >&2; exit 1 ;; esac
    os_token="{{ os() }}"; [ "$os_token" = "macos" ] && os_token=darwin
    case "{{ arch() }}" in x86_64|amd64) a=amd64 ;; aarch64|arm64) a=arm64 ;; *) echo "unsupported arch: {{ arch() }}" >&2; exit 1 ;; esac
    url="https://github.com/rhysd/actionlint/releases/download/v{{ actionlint_version }}/actionlint_{{ actionlint_version }}_${os_token}_${a}.${ext}"
    just _fetch-tool actionlint {{ actionlint_version }} "$url" true

_clang-format:
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{ os() }}-{{ arch() }}" in
        linux-x86_64|linux-amd64)      asset=clang-format-20_linux-amd64 ;;
        linux-aarch64|linux-arm64)     asset=clang-format-20_linux-arm64 ;;
        macos-aarch64|macos-arm64)     asset=clang-format-20_macos-arm-arm64 ;;
        macos-x86_64|macos-amd64)      asset=clang-format-20_macosx-amd64 ;;
        windows-x86_64|windows-amd64)  asset=clang-format-20_windows-amd64.exe ;;
        *) echo "unsupported {{ os() }}-{{ arch() }}" >&2; exit 1 ;;
    esac
    url="https://github.com/muttleyxd/clang-tools-static-binaries/releases/download/{{ clang_format_release }}/${asset}"
    just _fetch-tool clang-format {{ clang_format_version }} "$url" false

# Download a pinned tool into .cache/<name>-<version> and print its path; archive=true unpacks the download.
_fetch-tool name version url archive:
    #!/usr/bin/env bash
    set -euo pipefail
    DIR=".cache/{{ name }}-{{ version }}"
    BIN="$DIR/{{ name }}"
    [[ "{{ os() }}" == "windows" ]] && BIN="$BIN.exe"
    if [ ! -x "$BIN" ]; then
        mkdir -p "$DIR"
        echo "Fetching {{ name }} {{ version }} from {{ url }}" >&2
        curl -fsSL --retry 5 --retry-delay 30 --connect-timeout 30 --retry-all-errors "{{ url }}" -o "$DIR/{{ name }}.download"
        if [ "{{ archive }}" = true ]; then
            (cd "$DIR" && tar xf "{{ name }}.download" && rm -f "{{ name }}.download")
        else
            mv "$DIR/{{ name }}.download" "$BIN"
            chmod +x "$BIN"
        fi
    fi
    echo "$BIN"

# === Test ===

# Run the full scalalang munit suite.
test-scala *args='':
    #!/usr/bin/env bash
    set -uo pipefail
    BUILD=$(just _native-build)
    if [ -z "${POLYREGION_NATIVE_LIB_DIR:-}" ] && [ -n "$BUILD" ]; then
        export POLYREGION_NATIVE_LIB_DIR="$PWD/$BUILD/bindings/jvm"
    fi
    p=$(just _polypass-path)
    if [ -n "$p" ]; then export POLYPASS_PLUGINS="${POLYPASS_PLUGINS:-$p}"; fi
    cd frontend && {{ sbt }} 'pass/testFull' 'codegen/testFull' 'compiler/testFull' 'runtime-scala/testFull' 'ewgen/testFull' 'compiler-testsuite-scala/testFull' 'compiler-testsuite-cuda-host/testFull' {{ args }}

# Print the JVM suite rows of a test profile, one per line: id and target spec, tab separated. A row is a profile target whose backend a package capability of the dist serves and polyc compiles to an object (the launch layouts need one).
list-jvm-rows profile='emulators':
    #!/usr/bin/env bash
    set -euo pipefail
    dist="{{ env_var_or_default('POLYREGION_DIST', dist_dir) }}"
    exe=; [ "{{ os() }}" = windows ] && exe=.exe
    # the launch macros resolve against POLYFRONT_LIBRARY_PATH when set; only the linux-x86_64 dist carries the package
    root="${POLYFRONT_LIBRARY_PATH:-$dist/lib/polyregion/packages}"
    served=$(cat "$root"/*/capabilities 2> /dev/null | tr ',' '\n' | sed 's/.*@//' || true)
    objects=$({ "$dist/bin/polyc$exe" --help 2>&1 || true; } | sed -n 's/^[[:space:]]*\([^:]*\):[[:space:]]*Object_.*/\1/p' | tr '|' '\n')
    suite=$(mktemp)
    trap 'rm -f "$suite"' EXIT
    printf 'POLYTEST_DEFAULT_ENV+=:POLYREGION_TEST_PROFILE=%s\n' "{{ profile }}" > "$suite"
    rows=$(POLYTEST_SUITE="$suite" "$dist/bin/polytest$exe" --list-targets | while IFS= read -r target; do
        target="${target%$'\r'}"
        grep -qx "${target%%@*}" <<< "$served" || continue
        grep -qx "${target%%@*}" <<< "$objects" || continue
        printf '%s\t%s\n' "$(tr -cs '[:alnum:]\n' _ <<< "$target" | sed 's/_*$//')" "$target"
    done)
    if [ -n "$rows" ]; then
        printf '%s\n' "$rows"
    else
        echo "::notice::no jvm rows for {{ os() }}-{{ arch() }}: no profile target is served by the package and compiles to an object" >&2
    fi

# Run the Scala Spectra launch suite against one profile target; $EMULATORS selects a Polyregion emulator bundle.
test-jvm-scala target='host@native!host@*': (_test-jvm target "compiler-testsuite-spectra/testOnly polyregion.SpectraLaunchSuite")

# Run the Java Spectra launch suites against one profile target; $EMULATORS selects a Polyregion emulator bundle.
test-jvm-java target='host@native!host@*': (_test-jvm target "compiler-testsuite-java/testOnly polyregion.SpectraLaunchTest")

_test-jvm target command:
    #!/usr/bin/env bash
    set -uo pipefail
    dist="{{ env_var_or_default('POLYREGION_DIST', dist_dir) }}"
    export POLYREGION_NATIVE_LIB_DIR="${POLYREGION_NATIVE_LIB_DIR:-$dist/lib}"
    export POLYPASS_PLUGINS="${POLYPASS_PLUGINS:-$dist/lib/libpolypass.{{ dso }}}"
    export {{ libvar }}="$dist/lib:{{ libprev }}"
    if [ -n "${EMULATORS:-}" ]; then
        source "{{ repo }}/emulators/bundle-env.sh" "$EMULATORS"
        export POLYREGION_TEST_PROFILE=emulators POLYINVOKE_TEST_LOCK="${POLYINVOKE_TEST_LOCK:-0}"
    fi
    suite=$(mktemp)
    log=$(mktemp)
    marker=$(mktemp)
    trap 'rm -f "$suite" "$log" "$marker"' EXIT
    [ -n "${POLYREGION_TEST_PROFILE:-}" ] && printf 'POLYTEST_DEFAULT_ENV+=:POLYREGION_TEST_PROFILE=%s\n' "$POLYREGION_TEST_PROFILE" > "$suite"
    row="{{ target }}"
    while IFS= read -r kv; do export "${kv%$'\r'}"; done < <(POLYTEST_SUITE="$suite" "$dist/bin/polytest" --target-env "$row")
    targets="${row%%!*}"
    [ "$targets" = host@native ] || targets="host@native,$targets"
    export POLYREGION_TARGETS="$targets"
    cd frontend
    {{ sbt }} '{{ command }}' 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ] && ! grep -Eq 'Passed: Total [1-9]' "$log"; then
        # sbt can lose the console totals of a forked run, the junit reports still record what ran
        reports=$(find target/out -path '*/test-reports/*.xml' -newer "$marker" -exec cat {} + 2>/dev/null)
        occurrences() { grep -o "$1" <<<"$reports" | wc -l; }
        cases=$(occurrences '<testcase')
        skipped=$(occurrences '<skipped')
        failures=$(occurrences '<failure')
        errors=$(occurrences '<error')
        gaps=$(grep -c 'Test assumption in test .* failed: org.junit.AssumptionViolatedException: No compiled variant .* accepts ' "$log")
        assumptions=$(grep -c 'Test assumption in test .* failed:' "$log")
        if [ "$failures" -gt 0 ] || [ "$errors" -gt 0 ]; then
            echo "_test-jvm: no console totals, but the reports have $failures failures and $errors errors for {{ command }}" >&2
            grep -oE '<(failure|error)[^>]*' <<<"$reports" | head -5 >&2
            rc=1
        elif [ "$((cases - skipped))" -gt 0 ]; then
            echo "_test-jvm: no console totals, but $((cases - skipped)) test cases were reported for {{ command }}" >&2
        elif [ "$gaps" -gt 0 ] && [ "$gaps" -eq "$assumptions" ]; then
            echo "_test-jvm: no tests ran for {{ command }}: all $gaps cases skipped on a device capability gap (${POLYRT_PLATFORM:-$row})" >&2
            grep -m 1 'Test assumption in test .* failed:' "$log" >&2
        else
            echo "_test-jvm: no tests ran for {{ command }}" >&2
            rc=1
        fi
    fi
    exit "$rc"

# Run the javalang suites; the annotation processor compiles each offload region during javac.
test-java *args='':
    #!/usr/bin/env bash
    set -uo pipefail
    BUILD=$(just _native-build)
    if [ -z "${POLYREGION_NATIVE_LIB_DIR:-}" ] && [ -n "$BUILD" ]; then
        export POLYREGION_NATIVE_LIB_DIR="$PWD/$BUILD/bindings/jvm"
    fi
    p=$(just _polypass-path)
    if [ -n "$p" ]; then export POLYPASS_PLUGINS="${POLYPASS_PLUGINS:-$p}"; fi
    cd frontend && {{ sbt }} 'compiler-testsuite-java/test' 'compiler-testsuite-java21/test' {{ args }}

# Run the native ctest suite; device targets skip without a GPU/emulator. Extra ctest flags via *args.
test-native *args='': build-pass-native
    #!/usr/bin/env bash
    set -euo pipefail
    {{ msvc_reenter }}
    {{ core_guard }}
    BUILD=$(just _native-build)
    p=$(just _polypass-path)
    if [ -n "$p" ]; then export POLYPASS_PLUGINS="$p"; fi
    rm -f "$BUILD/Testing/Temporary/CTestCostData.txt"
    cmake --build "$BUILD" --target polyinvoke-tests-discover polycpp-tests-discover polyfc-tests-discover \
        polycommon-tests polyc-tests polyrt-tests polyreflect-rt-tests polytest-tests polytest-bin
    # force ctest colour on a terminal; auto (off) when piped to a log so it stays greppable
    junit="$BUILD/Testing/test-native.xml"; rm -f "$junit"
    rc=0; CLICOLOR_FORCE=$([ -t 1 ] && echo 1 || echo 0) ctest --test-dir "$BUILD" --timeout 600 --output-junit Testing/test-native.xml --no-tests=error {{ args }} || rc=$?
    pt="$BUILD/polytest/polytest"; [ -x "$pt" ] || pt="$pt.exe"
    if [ -f "$junit" ]; then
      "$pt" --skip-report "$junit" || [ "$rc" -ne 0 ] || rc=1
    fi
    exit $rc

# Print the test slices for a profile, one per line: id, shard label, and the ctest -L regex selecting the slice (tab separated); CI builds the slice matrix from this. polyfc-tests, when built, adds its run entries to the slice sizing.
list-shards profile='':
    #!/usr/bin/env bash
    set -euo pipefail
    {{ msvc_reenter }}
    BUILD=$(just _native-build)
    find_bin() { find "$BUILD" \( -name "$1" -o -name "$1.exe" \) -type f | head -1; }
    cmake --build "$BUILD" --target polycpp-tests >/dev/null
    extra=
    targets=$(cmake --build "$BUILD" --target help 2>/dev/null || true)
    if grep -q 'polyfc-tests' <<< "$targets"; then
        cmake --build "$BUILD" --target polyfc-tests >/dev/null
        extra=$(mktemp)
        trap 'rm -f "$extra"' EXIT
        POLYREGION_TEST_PROFILE="{{ profile }}" "$(find_bin polyfc-tests)" --list-bucket-weights > "$extra"
    fi
    POLYREGION_TEST_PROFILE="{{ profile }}" "$(find_bin polycpp-tests)" --list-shards ${extra:+--extra-weights "$extra"}

# Build the software emulator bundle -> emulators/out. linux: container (CONTAINER=docker overrides podman); macos/windows: native on the host via macos.sh / windows.bat
build-emulators:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{ repo }}/emulators"
    stamp=$(bash inputs.sh)
    case "{{ os() }}" in
      macos)   bash macos.sh "$PWD/out" ;;
      windows) cmd //c "windows.bat $(cygpath -w "$PWD" 2>/dev/null || echo "$PWD")\\out" ;;
      linux)
        TMP="${EMU_TMPDIR:-$HOME/.podman-tmp}"; mkdir -p "$TMP"
        TMPDIR="$TMP" {{ container }} build -f Dockerfile --build-context ci=../ci --target check -t polyemu .
        rm -rf out
        cid=$({{ container }} create polyemu)
        {{ container }} cp "$cid:/out" ./out
        {{ container }} rm "$cid" >/dev/null ;;
      *) echo "build-emulators: unsupported OS {{ os() }}" >&2; exit 1 ;;
    esac
    echo "$stamp" > out/.inputs.sha256

# Run the native ctest suite against the software emulators; extra ctest flags via *args.
test-native-with-emulators *args='': _pass-bundle
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ justfile_directory() }}
    p=$(just _polypass-path)
    if [ -n "$p" ]; then export POLYPASS_PLUGINS="$p"; fi
    [ -f emulators/out/env.sh ] || { echo "no emulators/out -- run 'just build-emulators' first"; exit 1; }
    bash emulators/check_inputs.sh emulators/out
    source emulators/out/env.sh
    {{ core_guard }}
    BUILD=$(just _native-build)
    export POLYREGION_TEST_PROFILE=emulators
    export POLYINVOKE_TEST_LOCK="${POLYINVOKE_TEST_LOCK:-0}"
    cmake --build "$BUILD" --target polyinvoke-tests-discover polycpp-tests-discover polyfc-tests-discover \
        polycommon-tests polyc-tests polyrt-tests polyreflect-rt-tests polytest-tests
    CLICOLOR_FORCE=$([ -t 1 ] && echo 1 || echo 0) ctest --test-dir "$BUILD" --timeout 600 --no-tests=error {{ args }}

# Run ctest against a relocated dist under QEMU-user.
test-native-qemu profile='' junit='qemu-test-results' *args='':
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ justfile_directory() }}
    SYSROOT="{{ sysroot_path }}"
    DIST="{{ justfile_directory() }}/native/out/polyregion-{{ build_type }}-{{ arch }}-dylib-dist"
    [ -d "$SYSROOT" ] || { echo "test-native-qemu: no sysroot at $SYSROOT" >&2; exit 1; }
    ls "$DIST"/bin/clang-[0-9]* >/dev/null 2>&1 || { echo "test-native-qemu: no clang-N in $DIST/bin" >&2; exit 1; }
    ci/qemu_shim.sh "{{ arch }}" "$DIST" "$SYSROOT"
    export POLYREGION_SYSROOT="$SYSROOT" QEMU_LD_PREFIX="$SYSROOT"
    just test-native-dist "{{ profile }}" "{{ junit }}" {{ args }}

# Run ctest against a relocated dist (CI download-artifact shape); profile ''|emulators|asan, junit = result-xml basename. POLYTEST_SLICE is a ctest -L regex (see list-shards).
test-native-dist profile='' junit='native-test-results' *args='':
    #!/usr/bin/env bash
    set -euo pipefail
    {{ msvc_reenter }}
    cd "{{ repo }}/native"
    tag="{{ build_type }}-{{ arch }}-{{ lib_kind }}"
    [ "{{ profile }}" = asan ] && tag="${tag}-asan"
    DIST="$PWD/out/polyregion-${tag}-dist"
    TESTS="$PWD/out/polyregion-test-${tag}-dist"
    export PATH="$DIST/bin:$PATH"
    export POLYREGION_BITCODE_DIR="$DIST/lib"
    if [ -s "$DIST/lib/libpolypass.{{ dso }}" ]; then
      export POLYPASS_PLUGINS="$DIST/lib/libpolypass.{{ dso }}"
    else
      export POLYPASS_PLUGINS="$DIST/lib/polypass.js"
    fi
    export POLYTEST_CLANG_DRIVER="$DIST/bin/clang++{{ exe }}"
    export POLYTEST_FLANG_DRIVER="$DIST/bin/flang-new{{ exe }}"
    export POLYTEST_POLYINFO="$DIST/bin/polyinfo{{ exe }}"
    libpath="$DIST/lib"
    if [ "{{ profile }}" = asan ]; then
      case "{{ os() }}" in
        macos) rt=$(echo "$DIST"/lib/clang/*/lib/darwin/libclang_rt.asan_osx_dynamic.dylib)
               export ASAN_OPTIONS=alloc_dealloc_mismatch=0,detect_leaks=0,verify_asan_link_order=0,strip_env=0,detect_container_overflow=0 ;;
        *)     rt=$(echo "$DIST"/lib/clang/*/lib/*/libclang_rt.asan.so)
               export ASAN_OPTIONS=alloc_dealloc_mismatch=0,detect_leaks=0,protect_shadow_gap=0,verify_asan_link_order=0,strip_env=0 ;;
      esac
      [ -e "$rt" ] || { echo "test-native-dist: no asan runtime under $DIST/lib/clang" >&2; exit 1; }
      # preloaded into run children only (the driver); ctest itself must not get it - it crashes under asan
      export POLYTEST_ASAN_PRELOAD="$rt"
      libpath="$DIST/lib:$(dirname "$rt")"
      for t in "$DIST"/lib/*-linux-*; do [ -d "$t" ] && libpath="${libpath}:$t"; done
      export UBSAN_OPTIONS=print_stacktrace=1
    fi
    export {{ libvar }}="${libpath}:{{ libprev }}"
    if [ "{{ profile }}" = emulators ]; then
      emu="{{ repo }}/emulators/out"
      bash "{{ repo }}/emulators/check_inputs.sh" "$emu"
      source "{{ repo }}/emulators/bundle-env.sh" "$emu"
      export POLYREGION_TEST_PROFILE=emulators POLYINVOKE_TEST_LOCK="${POLYINVOKE_TEST_LOCK:-0}"
    fi
    j=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo "${NUMBER_OF_PROCESSORS:-4}")
    to=600; if [ "{{ profile }}" = emulators ] || [ -n "${QEMU_LD_PREFIX:-}" ]; then to=1500; fi
    [ -n "${QEMU_LD_PREFIX:-}" ] && export POLYTEST_TIMEOUT_SCALE="${POLYTEST_TIMEOUT_SCALE:-2}"
    [ "{{ profile }}" = emulators ] && export POLYTEST_TIMEOUT_SCALE="${POLYTEST_TIMEOUT_SCALE:-4}"
    {{ core_guard }}
    junit="$TESTS/{{ junit }}.xml"; rm -f "$junit"
    rc=0; CLICOLOR_FORCE=$([ -t 1 ] && echo 1 || echo 0) ctest --test-dir "$TESTS" -j "$j" --timeout "$to" --output-on-failure --output-junit "$junit" --no-tests=error ${POLYTEST_SLICE:+-L "$POLYTEST_SLICE"} {{ args }} || rc=$?
    if [ -f "$junit" ]; then
      "$DIST/bin/polytest{{ exe }}" --skip-report "$junit" || [ "$rc" -ne 0 ] || rc=1
    fi
    exit $rc

# Smoke test of the emulator bundle (Vulkan on lavapipe, OpenCL on pocl[+rusticl], CUDA on gpuocelot/linux).
check-emulators bundle='':
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{ repo }}/emulators"
    b="{{ bundle }}"; bash check_inputs.sh "${b:-$PWD/out}"
    case "{{ os() }}" in
      macos)   exec bash macos.sh --check "${1:-$PWD/out}" ;;
      windows) exec cmd //c "windows.bat --check" ;;
      *)       exec bash run.sh {{ bundle }} ;;
    esac

# === Build wrappers ===

# Clone + bootstrap vcpkg at the native/.env pin and sync vcpkg.json's builtin-baseline. Idempotent.
build-vcpkg: _vcpkg-sync-baseline
    #!/usr/bin/env bash
    set -euo pipefail
    if [ ! -d vcpkg/.git ]; then git clone https://github.com/microsoft/vcpkg.git; fi
    git -C vcpkg fetch --depth=1 origin "$VCPKG_COMMIT"
    git -C vcpkg checkout "$VCPKG_COMMIT"
    BOOTSTRAP=bootstrap-vcpkg.sh
    [[ "{{ os() }}" == "windows" ]] && BOOTSTRAP=bootstrap-vcpkg.bat
    if [ ! -x vcpkg/vcpkg ] && [ ! -x vcpkg/vcpkg.exe ]; then
        (cd vcpkg && "./$BOOTSTRAP" -disableMetrics)
    fi
    echo "vcpkg ready at $PWD/vcpkg"

# Install the complete native dependency manifest.
build-vcpkg-deps: (_build-vcpkg-deps "")

# Install vcpkg deps to $VCPKG_INSTALLED_DIR for the current host/arch. An
# explicit port list lets LLVM bootstrap only its compression dependencies.
_build-vcpkg-deps ports:
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{ os() }}-{{ arch }}" in
        linux-x86_64|linux-amd64)       TRIPLET=linux-clang-amd64 ;;
        linux-aarch64|linux-arm64)      TRIPLET=linux-clang-aarch64 ;;
        linux-riscv64)                  TRIPLET=linux-clang-riscv64 ;;
        linux-arm|linux-armhf)          TRIPLET=linux-clang-arm ;;
        linux-ppc64le|linux-powerpc64le) TRIPLET=linux-clang-ppc64le ;;
        macos-x86_64|macos-amd64)       TRIPLET=darwin-clang-amd64 ;;
        macos-aarch64|macos-arm64)      TRIPLET=darwin-clang-arm64 ;;
        windows-x86_64|windows-amd64)   TRIPLET=x64-windows-static ;;
        windows-aarch64|windows-arm64)  TRIPLET=arm64-windows-static ;;
        *) echo "unsupported {{ os() }}-{{ arch }}" >&2; exit 1 ;;
    esac
    if [ -z "${VCPKG_ROOT:-}" ]; then
        echo "VCPKG_ROOT not set; run \`just build-vcpkg\` first or export VCPKG_ROOT" >&2; exit 1
    fi
    VCPKG_BIN="$VCPKG_ROOT/vcpkg"
    BOOTSTRAP="bootstrap-vcpkg.sh"
    [[ "{{ os() }}" == "windows" ]] && { VCPKG_BIN="$VCPKG_BIN.exe"; BOOTSTRAP="bootstrap-vcpkg.bat"; }
    if [ ! -x "$VCPKG_BIN" ]; then
        if [ -x "$VCPKG_ROOT/$BOOTSTRAP" ]; then
            (cd "$VCPKG_ROOT" && "./$BOOTSTRAP" -disableMetrics)
        else
            echo "vcpkg checkout incomplete at $VCPKG_ROOT (no $BOOTSTRAP); run \`just build-vcpkg\`" >&2; exit 1
        fi
    fi
    # Match native/CMakeLists.txt's default: qjs on Windows (hermes needs a non-MSVC compiler).
    DEFAULT_JS_ENGINE=hermes
    [[ "{{ os() }}" == "windows" ]] && DEFAULT_JS_ENGINE=qjs
    JS_ENGINE="${POLYC_JS_ENGINE:-$DEFAULT_JS_ENGINE}"
    # Match polyregion's sysroot pin so vcpkg ports compile against the same glibc/libstdc++.
    if [ -d "{{ sysroot_path }}" ]; then export CMAKE_SYSROOT="{{ sysroot_path }}"; fi
    # XXX vcpkg has no prebuilt binaries for these archs; force system cmake/ninja
    case "{{ arch }}" in riscv64|arm|ppc64le|s390x|loongarch64) export VCPKG_FORCE_SYSTEM_BINARIES=1 ;; esac
    if [ -n "{{ ports }}" ]; then
        SELECTION="ports={{ ports }}"
    else
        SELECTION="feature=$JS_ENGINE"
    fi
    echo "Installing vcpkg deps (triplet=$TRIPLET, $SELECTION, sysroot=${CMAKE_SYSROOT:-none}) -> $VCPKG_INSTALLED_DIR" >&2
    mkdir -p "$VCPKG_INSTALLED_DIR"
    if [ -n "{{ ports }}" ]; then
        read -ra PORTS <<< "{{ ports }}"
        QUALIFIED=()
        for PORT in "${PORTS[@]}"; do QUALIFIED+=("$PORT:$TRIPLET"); done
        "$VCPKG_BIN" install "${QUALIFIED[@]}" \
            --x-install-root="$VCPKG_INSTALLED_DIR" \
            --overlay-triplets=native/toolchains
    else
        "$VCPKG_BIN" install \
            --x-manifest-root=native \
            --x-install-root="$VCPKG_INSTALLED_DIR" \
            --x-feature="$JS_ENGINE" \
            --triplet="$TRIPLET"
    fi

# Rewrite native/vcpkg.json's `builtin-baseline` from $VCPKG_COMMIT. Cheap; safe to depend on.
_vcpkg-sync-baseline:
    #!/usr/bin/env bash
    set -euo pipefail
    BASELINE=$(jq -r '."builtin-baseline" // empty' native/vcpkg.json)
    if [ "$VCPKG_COMMIT" != "$BASELINE" ]; then
        echo "vcpkg.json builtin-baseline: $BASELINE -> $VCPKG_COMMIT (from native/.env)"
        jq --indent 2 --arg c "$VCPKG_COMMIT" '."builtin-baseline" = $c' native/vcpkg.json > native/vcpkg.json.tmp
        mv native/vcpkg.json.tmp native/vcpkg.json
    fi

# Build sysroot into sysroot/out/<arch> (CONTAINER=docker overrides podman)
build-sysroot:
    sysroot/build.sh {{ arch }} {{ container }}
    just prepare-sysroot

# Build the bundled LLVM/Clang/LLD/Flang/MLIR dist; cached on rerun.
build-llvm        extra='': _build-llvm-deps (_native "LLVM" extra)

# Native LLVM links its compression support statically. Darwin cross builds
# also stage target-architecture archives because they have no target sysroot;
# other cross builds use what is available in their sysroot.
_build-llvm-deps:
    #!/usr/bin/env bash
    set -euo pipefail
    TARGET="{{ arch }}"
    HOST=$(uname -m)
    # Git Bash runs as x64 under Windows-on-ARM and reports AMD64 even on an ARM64 host.
    if [ "{{ os() }}" = windows ]; then HOST="${VSCMD_ARG_HOST_ARCH:-${PROCESSOR_ARCHITECTURE:-$HOST}}"; fi
    TARGET=$(printf '%s' "$TARGET" | tr '[:upper:]' '[:lower:]')
    HOST=$(printf '%s' "$HOST" | tr '[:upper:]' '[:lower:]')
    case "$TARGET" in x86_64|amd64|x64) TARGET=x86_64 ;; aarch64|arm64) TARGET=arm64 ;; esac
    case "$HOST" in x86_64|amd64|x64) HOST=x86_64 ;; aarch64|arm64) HOST=arm64 ;; esac
    if [ "$TARGET" != "$HOST" ] && [ "{{ os() }}" != macos ]; then
        echo "Skipping native LLVM compression dependencies for cross target {{ arch }}"
        exit 0
    fi
    just _build-vcpkg-deps "zlib zstd"

# Build the AMDGPU/NVPTX device bitcode libs.
build-device-libs extra='': (_native "DEVICE_LIBS" extra)

# cmake-configure the polyregion native build.
configure         extra='': (_native "CONFIGURE"   extra)

# Build + stage the relocatable polyregion dist (bin/ + lib/); on linux-x86_64 it carries the Spectra package.
build-dist        extra='': _pass-bundle (_spectra-package extra) (_native "DIST" extra)

# Install the toolchain into the dist, then build the Spectra package with it and install the package alongside.
_spectra-package extra='':
    #!/usr/bin/env bash
    set -euo pipefail
    [ "{{ os() }}-{{ arch }}" = linux-x86_64 ] && [ "${POLYREGION_ASAN:-}" != ON ] && [ "${POLYC_PASS_BUNDLE:-dso}" = dso ] || exit 0
    just _native TOOLCHAIN "{{ extra }}"
    export POLYREGION_DIST="{{ dist_dir }}" POLYREGION_TEST_PROFILE=emulators
    cd spectra
    just build-package -DCMAKE_INSTALL_LIBDIR=lib
    cmake --install target/package --prefix "$POLYREGION_DIST" --component spectra-package

# Build + stage the test-only dist (test binaries + check_* sources).
build-test-dist   extra='': (_native "DIST_TEST"   extra)

# Smoke-check a built dist: compile hello/offload programs through clang/flang/polycpp/polyfc.
check-dist        extra='': (_native "CHECK"       extra)

# Run the mini-app matrix against a built dist + optional emulators.
check-miniapps:
    ./ci/check_miniapps.sh

# Restore the executable bit on dist binaries + shared libs (download-artifact strips it). args: dist dirs.
restore-exec-bits +dirs:
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{ os() }}" in macos) so='*.dylib' ;; windows) so='*.dll' ;; *) so='*.so*' ;; esac
    for d in {{ dirs }}; do
      if [ -d "$d/bin" ]; then find "$d/bin" -type f -exec chmod +x {} +; fi
      if [ -d "$d/lib" ]; then find "$d/lib" -type f -name "$so" -exec chmod +x {} +; fi
    done

# Extract a prebuilt sysroot tarball into sysroot/out/<arch> (CI downloads the tarball, not the tree).
prepare-sysroot:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{ repo }}/sysroot"
    rm -rf "out/{{ arch }}"; mkdir -p "out/{{ arch }}"
    tarball=$(ls -1 out/sysroot-*-{{ arch }}.tar.xz 2>/dev/null | head -1)
    [ -n "$tarball" ] || { echo "no sysroot tarball for {{ arch }} in out/" >&2; exit 1; }
    tar xf "$tarball" -C "out/{{ arch }}"
    echo "sysroot ready at sysroot/out/{{ arch }} (from $tarball)"

# List a dist's binary dependencies (file+objdump/otool/dumpbin per OS); diagnostic, never fails. arg: dist dir.
check-dist-deps dist:
    #!/usr/bin/env bash
    set -uo pipefail
    ls -lah "{{ dist }}/bin" "{{ dist }}/lib" 2>/dev/null || true
    case "{{ os() }}" in windows) exe=.exe ;; *) exe= ;; esac
    inspect() {
      [ -e "$1" ] || { echo "MISSING: $1"; return; }
      echo "== $(basename "$1") =="
      case "{{ os() }}" in
        macos)   otool -L "$1" || true ;;
        windows) dumpbin //dependents "$1" || true ;;
        *)       file "$1"; objdump -p "$1" | grep -E '^[[:space:]]+NEEDED' || true ;;
      esac
    }
    for b in polyc polycpp polyfc clang++ flang-new; do inspect "{{ dist }}/bin/${b}${exe}"; done
    for j in "{{ dist }}"/lib/*JNI*; do inspect "$j"; done

# Incremental build of all ninja targets.
build-all     extra='': build-pass-native (_build "all"     extra) check-fused

# Incremental build of the polyc driver.
build-polyc   extra='': (_build "polyc"   extra)

# Incremental build of the polycpp driver.
build-polycpp extra='': (_build "polycpp" extra)

# Incremental build of the polyfc driver.
build-polyfc  extra='': (_build "polyfc"  extra)

# Incremental build of an arbitrary ninja target (escape hatch for non-default names).
build target  extra='': (_build target    extra)

# BUILD a single ninja target; interpolation here keeps callers free of nested-paren deps.
_build target extra='':
    @just _native BUILD "-DTARGET={{ target }} {{ extra }}"

# Build + verify the fused driver (configure + polycpp + polyfc with POLYREGION_FUSED_DRIVER=ON); non-Windows only.
check-fused:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "{{ os() }}" == "windows" ]]; then
        echo "check-fused: skipped on windows"
        exit 0
    fi
    export POLYREGION_FUSED_DRIVER=ON
    just configure
    just build-polycpp
    just build-polyfc

# === ASan variants ===

# cmake-configure the ASan+UBSan build.
configure-san extra='':
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{ os() }}-{{ arch }}" in
        linux-x86_64)               tc=linux-clang-amd64-asan ;;
        linux-aarch64)              tc=linux-clang-aarch64-asan ;;
        macos-arm64)                tc=darwin-clang-arm64-asan ;;
        macos-x86_64|macos-amd64)   tc=darwin-clang-amd64-asan ;;
        *) echo "configure-san: unsupported {{ os() }}-{{ arch }}" >&2; exit 1 ;;
    esac
    POLYREGION_ASAN=ON just configure "-DCMAKE_TOOLCHAIN_FILE={{ justfile_directory() }}/native/toolchains/${tc}.cmake {{ extra }}"

# Incremental build of a ninja target in the -asan tree.
build-san target='all' extra='':
    POLYREGION_ASAN=ON just build {{ target }} "{{ extra }}"

# Build + stage the relocatable -asan dist.
build-dist-san extra='':
    POLYREGION_ASAN=ON just build-dist "{{ extra }}"

# Build + stage the -asan test dist.
build-test-dist-san extra='':
    POLYREGION_ASAN=ON just build-test-dist "{{ extra }}"

# Run the native ctest suite against the -asan tree; extra ctest flags via *args.
test-native-san *args='':
    #!/usr/bin/env bash
    set -euo pipefail
    export POLYREGION_ASAN=ON
    {{ core_guard }}
    BUILD=$(just _native-build)
    CLICOLOR_FORCE=$([ -t 1 ] && echo 1 || echo 0) ctest --test-dir "$BUILD" --no-tests=error {{ args }}

# Run `cmake -DACTION=<action> -P native/build.cmake`. Auto-passes -DCMAKE_SYSROOT if it exists.
_native action extra='':
    #!/usr/bin/env bash
    set -euo pipefail
    {{ msvc_reenter }}
    SYSROOT_FLAG=()
    [ -d "{{ sysroot_path }}" ] && SYSROOT_FLAG=(-DCMAKE_SYSROOT="{{ sysroot_path }}")
    cd native && cmake -DCMAKE_BUILD_TYPE={{ build_type }} -DARCH={{ arch }} -DACTION={{ action }} ${SYSROOT_FLAG[@]+"${SYSROOT_FLAG[@]}"} {{ extra }} -P build.cmake

# === Clean ===

# Remove a set of build outputs; patterns is a shell glob list, name prefixes the message.
_clean name patterns:
    #!/usr/bin/env bash
    set -uo pipefail
    shopt -s nullglob
    paths=()
    for p in {{ patterns }}; do
        [ -e "$p" ] && paths+=("$p")
    done
    [ ${#paths[@]} -eq 0 ] && { echo "{{ name }}: nothing to remove"; exit 0; }
    echo "{{ name }}: ${paths[*]}"
    rm -rf "${paths[@]}"

# Remove the LLVM build trees (preserves llvm-patches* sources).
clean-llvm: (_clean "clean-llvm" "native/out/llvm-Release-* native/out/llvm-Debug-* native/out/llvm-RelWithDebInfo-*")

# Remove the staged polyregion dist + test dist + dist-check build.
clean-dist: (_clean "clean-dist" "native/out/polyregion-*-dist native/out/build-dist-check-*")

# Remove the built sysroots (sysroot/out: tarballs + extracted trees).
clean-sysroot: (_clean "clean-sysroot" "sysroot/out")

# Remove the repo-local vcpkg clone from `just build-vcpkg`; leaves $VCPKG_ROOT alone if it points elsewhere.
clean-vcpkg:
    #!/usr/bin/env bash
    set -uo pipefail
    if [ -d vcpkg/.git ]; then
        echo "clean-vcpkg: ./vcpkg"
        rm -rf vcpkg
    else
        echo "clean-vcpkg: nothing to remove"
    fi

# Remove polyregion CMake build trees + cached vcpkg install (forces a fresh configure).
clean-build: (_clean "clean-build" "native/out/build-* native/cmake-build-* native/.vcpkg")

# Run all clean recipes in parallel.
[parallel]
clean-all: clean-llvm clean-dist clean-sysroot clean-vcpkg clean-build

# === Aggregate ===

# Local mirror of the CI checks.
ci: check-codegen check-format check-ci test-bindgen

# === Internal ===

_polypass-path:
    #!/usr/bin/env bash
    for p in "$PWD/native/polyc/libpolypass.so" "$PWD/native/polyc/libpolypass.dylib" "$PWD/native/polyc/libpolypass.dll"; do
        if [ -s "$p" ]; then echo "$p"; break; fi
    done

# Locate the newest configured build dir (native/out/build-* or native/cmake-build-*); honours $POLYREGION_NATIVE_BUILD.
_native-build:
    #!/usr/bin/env bash
    set -uo pipefail
    shopt -s nullglob
    if [ -n "{{ native_build }}" ]; then echo "{{ native_build }}"; exit 0; fi
    caches=(native/out/build-*/CMakeCache.txt native/cmake-build-*/CMakeCache.txt)
    # variant trees (-fused, -asan) are only selected when the matching env asks for them
    kept=()
    for c in ${caches[@]+"${caches[@]}"}; do
        case "$c" in
            */build-dist-check-*/CMakeCache.txt) ;;
            */build-*-asan/CMakeCache.txt)  [ "${POLYREGION_ASAN:-}" = "ON" ] && kept+=("$c") ;;
            */build-*-fused/CMakeCache.txt) [ "${POLYREGION_FUSED_DRIVER:-}" = "ON" ] && kept+=("$c") ;;
            *) [ "${POLYREGION_ASAN:-}" != "ON" ] && [ "${POLYREGION_FUSED_DRIVER:-}" != "ON" ] && kept+=("$c") ;;
        esac
    done
    caches=(${kept[@]+"${kept[@]}"})
    [ ${#caches[@]} -eq 0 ] && exit 0
    ls -td "${caches[@]}" | head -1 | xargs -r dirname
