# zword command and feature reference

This is the detailed command reference and per-format behaviour that used to be in the README. For a first introduction, read the [README](../README.md) and the [agent quickstart](quickstart-agents.md).

## Current commands

```text
zword inspect <path> [--offset N] [--limit N]
zword dyld-image <binary-id> <image-index> [--subcache BINARY_ID]... [--store DIR]
zword dyld-select <binary-id> <image-index> [--subcache BINARY_ID]... [--store DIR]
zword fileset-image <binary-id> <ordinal> [--store DIR]
zword fileset-select <binary-id> <ordinal> [--store DIR]
zword fileset-bytes <binary-id> <ordinal> <segment-index> [--store DIR] [--offset N] [--limit N]
zword macho-slice-select <universal-binary-id> <slice-index> [--store DIR]
zword macho-slice-bytes <slice-view-id> [--store DIR] [--offset N] [--limit N]
zword pe-imports <binary-id> [--store DIR] [--offset N] [--limit N]
zword pe-delay-imports <binary-id> [--store DIR] [--offset N] [--limit N]
zword pe-exports <binary-id> [--store DIR] [--offset N] [--limit N]
zword resources <file> [--type T] [--id ID] [--lang LANG] [--decode] [--items N] [--hex OFFSET:LENGTH] [--string ID | --message ID] [--mui FILE]... [--no-auto-mui] [--offset N] [--limit N]
zword cil-instructions <binary-id> <method-token-hex> [--store DIR] [--offset N] [--limit N]
zword cil-control-flow <binary-id> <method-token-hex> [--store DIR] [--offset N] [--limit N]
zword cil-persist <binary-id> <method-token-hex> [--store DIR]
zword cil-read <binary-id> <method-token-hex> <artifact-id> [--store DIR] [--offset N] [--limit N]
zword cil-decompile <binary-id> <method-token-hex> [--store DIR]
zword cil-read-decompilation <binary-id> <method-token-hex> <artifact-id> [--store DIR] [--offset N] [--limit N]
zword cil-sweep-prepare <binary-id> [--store DIR]
zword cil-sweep-run <binary-id> <sweep-id> [--store DIR] [--max-methods N]
zword cil-sweep-progress <binary-id> <sweep-id> [--store DIR]
zword cil-sweep-page <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword dex-class-methods <binary-id> <class-index> [--store DIR] [--offset N] [--limit N]
zword dex-method-code <binary-id> <class-index> <method-index> [--store DIR] [--offset N] [--limit N]
zword dex-method-instructions <binary-id> <class-index> <method-index> [--store DIR] [--offset N] [--limit N]
zword dex-persist <binary-id> <class-index> <method-index> [--store DIR]
zword dex-read <binary-id> <class-index> <method-index> <artifact-id> [--store DIR] [--offset N] [--limit N]
zword dex-decompile <binary-id> <class-index> <method-index> [--store DIR]
zword dex-read-decompilation <binary-id> <class-index> <method-index> <artifact-id> [--store DIR] [--offset N] [--limit N]
zword dex-sweep-prepare <binary-id> [--store DIR]
zword dex-sweep-run <binary-id> <sweep-id> [--store DIR] [--max-methods N | --all [--workers N] [--result-pages]]
zword dex-sweep-progress <binary-id> <sweep-id> [--store DIR]
zword dex-sweep-page <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword jvm-method <binary-id> <method-index> [--store DIR] [--offset N] [--limit N]
zword jvm-decompile <binary-id> <method-index> [--store DIR]
zword jvm-read-decompilation <binary-id> <method-index> <artifact-id> [--store DIR] [--offset N] [--limit N]
zword jvm-sweep-prepare <binary-id> [--store DIR]
zword jvm-sweep-run <binary-id> <sweep-id> [--store DIR] [--max-methods N]
zword jvm-sweep-progress <binary-id> <sweep-id> [--store DIR]
zword jvm-sweep-classes <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword jvm-sweep-page <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword wasm-function <binary-id> <index> [--store DIR] [--offset N] [--limit N]
zword wasm-persist <binary-id> <index> [--store DIR]
zword wasm-read <binary-id> <index> <artifact-id> [--store DIR] [--offset N] [--limit N]
zword wasm-decompile <binary-id> <index> [--store DIR]
zword wasm-read-decompilation <binary-id> <index> <artifact-id> [--store DIR] [--offset N] [--limit N]
zword wasm-sweep-prepare <binary-id> [--store DIR]
zword wasm-sweep-run <binary-id> <sweep-id> [--store DIR] [--max-functions N]
zword wasm-sweep-progress <binary-id> <sweep-id> [--store DIR]
zword wasm-sweep-page <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword source-import <directory> [--store DIR]
zword source-inventory <snapshot-id> [--store DIR] [--offset N] [--limit N]
zword source-search <snapshot-id> <query> [--store DIR] [--offset N] [--limit N]
zword source-read <snapshot-id> <path> [--store DIR] [--offset N] [--limit N]
zword source-build-symbols <snapshot-id> [--edition 2024] [--store DIR]
zword source-symbols <snapshot-id> <index-id> <name> [--role definition|reference] [--store DIR] [--offset N] [--limit N]
zword ipsw-inventory <path> [--offset N] [--limit N]
zword img4-inspect <path> [--byte-offset N] [--limit N]
zword materialize <archive> <entry-index> [--output-dir DIR] [--max-bytes N]
zword materialize-slice <fat-mach-o> <slice-index> [--output-dir DIR] [--max-bytes N]
zword materialize-img4-payload <path> [--output-dir DIR] [--max-bytes N]
zword decode-img4-payload <path> [--output-dir DIR] [--max-bytes N]
zword materialize-dmg-volume <path> <index> [--output-dir DIR] [--max-bytes N]
zword hfs-catalog <path> [--cursor JSON] [--limit N]
zword apfs-directory <path> <volume-oid> [--inode N] [--offset N] [--limit N]
zword apfs-file-extents <path> <volume-oid> <inode> [--offset N] [--limit N]
zword materialize-apfs-file <path> <volume-oid> <inode> [--output-dir DIR] [--max-bytes N]
zword materialize-hfs-file <path> <locator-json> [--output-dir DIR] [--max-bytes N]
zword import <path> [--store DIR] [--max-input-bytes N]
zword analyze <path> --address 0xADDRESS [--store DIR] [--max-input-bytes N]
zword analyze-id <binary-id> --address 0xADDRESS [--store DIR]
zword decompile-id <binary-id> --address 0xADDRESS [--graph-artifact-id ID] [--store DIR]
zword read-decompilation <binary-id> 0xADDRESS <artifact-id> [--offset N] [--limit N]
zword read-decompilation-diagnostics <binary-id> 0xADDRESS <artifact-id> [--offset N] [--limit N]
zword read-semantic-document <binary-id> 0xADDRESS <artifact-id> <ir|ssa|hir|go_recovery|macho_cleanup> [--offset N] [--limit N]
zword read <binary-id> 0xADDRESS [--store DIR] [--offset N] [--limit N] [--artifact-id ID]
zword sweep-prepare <binary-id> [--store DIR] [--max-candidates N]
zword sweep-run <binary-id> <sweep-id> [--store DIR] [--max-candidates N]
zword sweep-export <file-or-binary-id> --output FILE [--store DIR] [--workers N]
zword sweep-progress <binary-id> <sweep-id> [--store DIR]
zword sweep-page <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword sweep-integrity <binary-id> <sweep-id> [--kind native|cil|dex|jvm|wasm] [--store DIR] [--offset N] [--limit N]
zword sweep-ranges <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword sweep-inline-data <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword xref-build <binary-id> <sweep-id> [--include-data] [--store DIR]
zword xref-to <binary-id> <index-id> 0xTARGET [--store DIR] [--offset N] [--limit N]
zword xref-from <binary-id> 0xADDRESS <graph-artifact-id> [--store DIR] [--offset N] [--limit N]
zword read-native-bytes <binary-id> 0xADDRESS [--store DIR] [--length N] [--allow-short]
zword instructions-at <binary-id> 0xADDRESS [--store DIR] [--count N]
zword catalog [--binary-id ID] [--store DIR] [--offset N] [--limit N]
zword strings-build <binary-id> [--store DIR]
zword strings <binary-id> [--index-id ID] [--query TEXT] [--ignore-case] [--min-length N] [--encoding ascii|utf8|utf16le] [--section NAME] [--address 0xADDRESS] [--store DIR] [--offset N] [--limit N]
zword strings-xrefs <binary-id> [string filters] [--reference-index-id ID] [--max-references N] [--store DIR] [--offset N] [--limit N]
zword functions <binary-id> [--sweep-id ID] [--name NAME] [--name-contains TEXT] [--ignore-case] [--address 0xADDRESS] [--containing 0xADDRESS] [--status complete|partial|unsupported|failed|pending] [--probe-limit N] [--store DIR] [--offset N] [--limit N]
zword symbols <binary-id> [--view all|static|dynamic|imports|exports] [--query TEXT] [--ignore-case] [--store DIR] [--offset N] [--limit N]
zword decompile-at <binary-id> 0xADDRESS [--limit N] [--store DIR]
```

Commands write JSON to stdout. `analyze` captures an immutable input and records a reachable disassembly graph for x86-64, AArch64, linked i386 ELF or PE, and linked little-endian ARM32 ELF in ARM or Thumb mode. `decompile-id` lifts a stored graph into IR and SSA and persists C-like pseudocode with byte and address provenance. Unsupported effects and uncertain function boundaries remain explicit. `sweep-prepare` discovers candidates and records unexplored executable ranges. Repeated `sweep-run` calls decompile bounded slices. Separate processes can claim different candidates concurrently and resume after restart. Stored graphs, pseudocode, and diagnostic pages use immutable artifact IDs.

`inspect` recognizes IMG4/IM4P wrappers, PS5 SLB2 v3 outer tables, UDIF disk images, encrypted DMG signatures, HFS volumes, APFS containers, dyld shared caches, and Java class headers by content. `img4-inspect` reports wrapper metadata and the payload offset. `materialize-img4-payload` copies the original payload bytes with their encoding intact. `decode-img4-payload` expands supported plaintext `complzss` and LZFSE into a separate child, capped at 1 GiB by default. `materialize-dmg-volume` decodes one supported UDIF block map into a raw volume. APFS inspection verifies supported checkpoints and reports volume metadata. Use `hfs-catalog` and `materialize-hfs-file` to select an ordinary data fork without mounting the volume. Dyld inspection reports mappings, image paths, and subcache references for the supplied file.

Successful MCP ZIP, Mach-O slice, Image4, and UDIF materializations return an `origin_id`. Save this alongside the child binary ID. `read_child_origin` and `zword child-origin` reopen its digest-verified source record after restart, including when the parent and child snapshots are offline. [Agent workflow](agent-workflow.md)

For core WebAssembly modules, `inspect` inventories functions, imports, and exports. `wasm-function` shows validated operators, exact byte spans, and bounded operand and control stack previews. Use `wasm-persist` once, then `wasm-read` with the returned ID for verified operator pages after restart. `wasm-decompile` saves structured stack pseudocode with per-operator byte provenance, and `wasm-read-decompilation` pages it with its own artifact ID.

For Android DEX, `dex-decompile` saves register-slot pseudocode for integer and floating-point operations, checked branches and switches, and supported calls, fields, arrays, and references. Calls retain their encoded method IDs, dispatch kinds, register arguments, and any linked `move-result`. Paged exception regions retain protected ranges and ordered catch targets. Dynamic invocation, array-data fills, and analysis budgets can still produce partial results. `dex-read-decompilation` reopens saved profiles by artifact ID after restart. Use `dex-persist` and `dex-read` for an immutable decoded instruction artifact.

Use `android-jni-binding <apk-id> <dex-member-index> <elf-member-index> <class-index> <method-index>` on an imported APK. Use the original archive indexes and the DEX global method ID. The result records the declared signature, the library initializer, and a static ELF export candidate for a supported ARM64 or x86-64 library. Runtime resolution remains unknown. Use `read-android-jni-binding <binding-id>` to retrieve the saved evidence after detaching the original APK.

Materialize the selected ELF member, import it, and save the native decompilation with `decompile --detail full` at the binding's candidate address. Use `android-jni-render <binding-id> <native-artifact-id>` to apply the verified declaration to supported void bodies. The result identifies the original native pins and any remaining assumptions. The two saved artifacts can be used after restart with the APK and ELF snapshots detached.

A binding can also record original call-site evidence for a supported Android Bionic `TIOCSWINSZ` operation. The typed view applies its three-argument contract to that exact site when the proof matches the saved graph. See the [Android request definition](https://android.googlesource.com/platform/bionic/+/android-15.0.0_r1/libc/kernel/uapi/asm-generic/ioctls.h) and [Bionic call implementation](https://android.googlesource.com/platform/bionic/+/android-15.0.0_r1/libc/bionic/ioctl.cpp).

For Java class files, use `inspect` to find method indexes and `jvm-decompile` to save stack-slot pseudocode, source byte spans, and ordered exception table entries. The current profile also renders standard lambda, string concatenation, and null constant bootstraps. Other bootstrap calls retain their metadata and report partial coverage when their stack effects can be determined. `jvm-read-decompilation` pages saved artifacts from both profile versions after restart. `jvm-method` pages structural instruction boundaries and encoded operands by byte offset.

For a whole Java class, JAR, JMOD 1.0, or ZIP containing class files, prepare a sweep and run bounded slices using its `sweep_id`. Multiple processes can share the store and claim different methods. `jvm-sweep-classes` lists the original class members and class inventory diagnostics. `jvm-sweep-page` gives the class binary ID, method index, status, and saved pseudocode pin. Materialize a nested JAR before preparing its sweep.

Use `dex-sweep-prepare` to get a sweep ID for one standard DEX. Run `dex-sweep-run --all` to process the sweep in one command, or use `--max-methods` for bounded slices. The full run accepts `--workers` from 1 to 16 and defaults to 1. On Linux and macOS, the effective batch size and worker count also depend on the process's open-file limit. Multiple CLI or MCP processes can share a sweep ID and claim different methods. If all remaining methods are claimed by other workers, the full run returns the current progress. Rerun it with the same sweep ID to resume unfinished work.

`dex-sweep-page` lists the class index, global method ID, status, and saved pseudocode pin for each result. Add `--result-pages` to a full run to stream a progress object followed by the same page objects as newline-delimited JSON. New sweeps use profile v3. Existing v1 and v2 plans resume with their original renderers and pins. For an APK with several DEX members, materialize and sweep each member separately.

Use `source-import` to capture an immutable directory snapshot with file digests, literal UTF-8 search, and byte paging. Build a Rust syntax index with `source-build-symbols`, then use its `index_id` with `source-symbols` for exact-name lookup. Results give the declaration or reference kind, relative path, file digest, one-based line, and half-open byte range. Raw identifiers are searchable without `r#`. The index records Rust syntax, including macro invocation names. Name resolution, type inference, and macro expansions are outside its coverage.

Use `wasm-sweep-prepare` and `wasm-sweep-run` to process all local function bodies in a core module. Multiple CLI or MCP processes sharing the store can run slices against one sweep ID. `wasm-sweep-page` identifies every function index and pins each saved pseudocode result. The imported function prefix is counted separately because those functions have no local body.

For managed PE, `inspect` reports the CLI directory, MethodDef tokens, and available CIL body ranges. Use `cil-decompile` for stack-slot pseudocode and `cil-read-decompilation` to reopen the result by artifact ID. Saved rows include IL offsets, file offsets, and source bytes. The v2 profile follows the stack effects of supported calls, constructors, and field and string instructions. Generic method instantiations, indirect calls, and exception handling can produce partial coverage. Use `cil-instructions` for encoded instructions and `cil-persist` with `cil-read` for saved transfer and exception boundary records.

Use `cil-sweep-prepare` and repeated `cil-sweep-run` calls to process a whole managed assembly. Agents can share the sweep ID across CLI and MCP processes. `cil-sweep-page` gives each MethodDef token, its coverage status, and a saved pseudocode pin. Bodyless methods report `absent` and count as unsupported in sweep progress.

For dyld caches, `dyld-image` reports the selected embedded Mach-O header, command headers, and verified segment and section backing. Use `dyld-select` for a binary ID that analyzes a selected image at its original virtual addresses across verified cache files.

For universal Mach-O, `macho-slice-select` and the `select_macho_slice` MCP tool create an 80-byte view backed by the imported universal binary. Use the view ID for targeted analysis and sweeps at the original virtual addresses. `macho-slice-bytes` and `read_macho_slice_bytes` return bounded pages with offsets into both the slice and the parent. Use `materialize-slice` when you need a standalone thin file.

For a clear ARMv7 Mach-O, an `armv7_macho_entry` record identifies the observed tagged entry and a verified Thumb interval. Pass its canonical `start` to `decompile` or `decompile-at` on the thin image or retained view. This route analyzes the bounded entry and records direct calls without following their off-window destinations. The result remains partial where ARMv7 Darwin arguments or ABI effects are unresolved. Use the canonical address and returned pins to reopen the graph and pseudocode.

For PE32 and PE32+ images, `pe-imports`, `pe-delay-imports`, and `pe-exports` page their respective tables with original file offsets. For an ARM64X, ARM64EC or x86 CHPE hybrid image, `inspect` adds a `pe_hybrid` section: the code map with each range's architecture (ARM64, ARM64EC, x64, x86) and file offset, the entry-point ranges, redirections, auxiliary IATs, the extra x64 runtime functions and the x64 view that the ARM64X dynamic relocations describe, with `partial_reasons` for rows that do not check. Sweeps of ARM64X images from profile v121, `analyze`, `decompile` and `instructions-at` decode each range with its own instruction set and label candidates with `code_architecture`. Delay imports include both the encoded lookup and address table values. Exports include aliases and forwarder strings. The managed `cil-control-flow` command pages transfers and target validation for one method. For Mach-O filesets, `inspect` lists embedded images. Use `fileset-image` and `fileset-bytes` for original segment mappings and bytes. Use `fileset-select` to create a member-specific binary ID for the native analysis and sweep commands.

Use `apfs-directory` to page catalog entries from the selected live APFS checkpoint. Pass a regular file's inode to `apfs-file-extents` to page verified catalog mappings or to `materialize-apfs-file` to stream its data fork to a content-addressed child. Extraction supports empty files and ordinary fragmented files up to 64 MiB. Encrypted, compressed, sparse, and shared forks have explicit unsupported states.

## Apple platform commands

```text
zword kernel <path> [--view summary|kexts|syscalls|mach-traps|mig|classes|names|find|pointer|callers] [--kext BUNDLE_ID] [--query TEXT] [--address 0xADDRESS] [--store DIR] [--offset N] [--limit N]
zword kernel-sweep <path> [--kext BUNDLE_ID]... [--workers N] [--time-budget S] [--store DIR]
zword dyld-cache <cache> <action> ...
zword firmware <operation> <input> ...
zword firmware inspect <flash.bin> --arch cortex-m --base <address>
zword firmware select <flash.bin> --arch cortex-m --base <address> [--store DIR]
zword apple <path> <operation> [--member NAME] [--aea-key KEY] [--aea-private-key PEM] ...
```

For a little-endian Cortex-M flash dump with its vector table at file offset zero,
pass the address corresponding to that offset. For example, for an STM32 dump
starting at `0x08000000`:

```sh
zword firmware inspect flash.bin --arch cortex-m --base 0x08000000
view=$(zword firmware select flash.bin --arch cortex-m --base 0x08000000)
id=$(printf '%s' "$view" | jq -r .binary_id)
entry=$(printf '0x%x' "$(printf '%s' "$view" | jq -r .view.entry)")
zword analyze-id "$id" --address "$entry"
zword read "$id" "$entry"
```

The first two words are the initial stack pointer and Thumb reset vector. The
view clears bit 0 of the vector for its entry address and records Thumb mode.
A Cortex-M core executes only Thumb, so every halfword-aligned address in the
flash segment decodes as Thumb, without a sweep spreading the mode from reset.
Flash after the first two words can contain code, data, and more vectors; no
other handlers or RAM regions are inferred. `--arch arm` retains its existing
raw ARM instruction interpretation.

`kernel` reads an IM4P, raw or fileset kernelcache and answers about its kexts, system calls, Mach traps, MIG routines, IOKit classes and vtables, fixed-up pointers and callers across kexts; names derived from tables and vtables are labelled inferred with their source. `kernel-sweep` runs resumable per-kext sweeps. `dyld-cache` reads a split dyld shared cache (subcaches and `.symbols`, slide info v1-v5, cross-image stubs, ObjC tables) and `select` returns a cache-aware image view. `firmware` handles iBoot, SecureROM, SEP, DeviceTree, trust caches and IM4M, with an inferred load base and its evidence; `decrypt` needs a user-supplied IV and key. `apple` reads IPSW and OTA components, APFS OS volumes (sealed, snapshots, firmlinks, compressed, sparse and cloned files), pbzx, xz, Apple Archive and AEA containers and RTKit firmware; AEA profile 1 is decrypted only with `--aea-key` or `--aea-private-key`. Run `zword <command> --help` for each command's operations and options. The MCP tools are `kernelcache`, `kernelcache_select_kext`, `dyld_cache`, `apple_firmware` and `apple_platform`.

## One-call questions

These commands answer a question about a native binary from a file path or a binary ID alone. A path is imported on first use, and no sweep is needed:

```text
zword find-function <path-or-id> <name> [--contains] [--ignore-case] [--detail brief|full]
zword function-at <path-or-id> <address> [--detail brief|full]
zword function-coverage <path-or-id>
zword decompile <path-or-id> [<name-or-0xaddress>] [--entry | --export NAME] [--text] [--max-bytes N] [--offset N] [--detail brief|full]
zword xrefs <path-or-id> <name-or-0xaddress> [--detail brief|full]
zword callers <path-or-id> <name-or-0xaddress> [--detail brief|full]
zword callees <path-or-id> <name-or-0xaddress> [--detail brief|full]
zword find-string <path-or-id> <text> [--exact] [--ignore-case] [--detail brief|full]
zword prepare <path-or-id> [--wait] [--no-strings]
```

The seven question commands print a brief answer by default: the whole answer, its `status`, `partial` (the incomplete sources of a partial answer), `inferred` (the keys whose content is inferred), and `binary_id` when the target was a path. `--detail full` prints the same answer with its provenance: index summaries and IDs, artifact pins, coverage, function extents and evidence, every call or string site, the `input` record of a path, and the notes. Every key of a brief answer has the same value in the full answer. `decompile --text` prints the pseudocode alone either way. See [brief and full answers](agent-workflow.md#brief-and-full-answers).

Each command prepares what it needs inside the call: a function index from discovery and the image's name tables, a quick reference index from one linear decode of the indexed functions, and a string index. Preparation is bounded by `--budget-ms` (default 2000). A result with `status: "preparing"` carries a progress fraction and is continued by running the same command again. `decompile` returns the whole function, and pages only when it exceeds `--max-bytes`. Function starts found by decoding, extents without a declared size, and reference rows are inferred, and results say which is which. The MCP tools `find_function`, `function_at`, `decompile`, `xrefs`, `callers`, `callees`, and `find_string` are the same operations. On a kernelcache, `--kext BUNDLE_ID` answers for one kext; on a dyld shared cache path, `--image` answers for one cached image by index, install name or basename (the two cannot be combined). See [the agent workflow](agent-workflow.md#one-call-tools).

`find-function` prints its rows in `matches`, which was called `functions` before. Each row has a `kind`, a `section` (or `null` when the header tables name none), and `decompilable`, plus `decompilable_reason` when that is false. `kind` is one of four values:

- `function`: a function start in the function index.
- `import_thunk`: a stub or PLT entry that jumps through an import slot.
- `import`: an import slot that the loader fills with the imported address. It is not code.
- `data`: a symbol-table name for an address that no table or discovery marks as a function start, such as a variable, a constant or a pointer. It is not code.

`function` and `import_thunk` rows are code (`decompilable: true`). `import` and `data` rows are not code. A `data` row adds `pointee`: what its stored bytes hold, read through Mach-O fixups (with the arm64e `pac` key and diversity), ELF relative relocations or import slots. `next` is written from the kinds on the page. `function-at` on an address in a gap that a data symbol holds adds `data_symbol`. The MCP tool `resolve_data` reads one data symbol in full. See [the agent quick start](quickstart-agents.md#3-one-question-one-call) for every `pointee` kind.

In a full answer to a call that named a path, `input.imported` is `true` when the call copied the file into the store. It is `false` when the store already held the same bytes, for example because an earlier call or another process imported them, a saved path record matched (`path_check: "sampled"`, not on Windows), or a concurrent call published the copy first. The `binary_id` is the SHA-256 of the file, so it is valid either way.

`zword sweep-run <binary-id> <sweep-id> --all [--workers N] [--time-budget S] [--candidate-deadline-ms N]` runs a prepared sweep to completion in one process and can be interrupted and resumed. The MCP server runs the same sweep as a background job with `start_sweep`, `sweep_job_status`, and `cancel_sweep`.

`sweep-export` prepares or resumes the native sweep and exports its saved pseudocode through the same verified store readers used by MCP. The destination must be a new path in an existing directory on a filesystem with hard-link support. The TSV has no header. Each row contains the hexadecimal candidate address, sweep result status, standard base64 of the UTF-8 pseudocode, and a JSON object with artifact pins and any text metadata. A row with no pseudocode has an empty third field. The command prints a JSON summary with the sweep ID, discovery and result counts, and the number of rows exported. Unsupported or failed discovery and interrupted runs that leave pending work have `exported: null`. Retry with the same store and discovery options to resume.

For AArch64 register-width evidence, read the pinned decompilation's `ir` document with `read-semantic-document` or the MCP tool `read_semantic_document`. Base64-decode each `data_base64` page, concatenate bytes in order using `next_offset`, then parse the JSON. For a simple local witness, look for an exact `write` to the register slice `{"root":"x0","low_bit":0,"bits":32}` with `zero_extend_upper:true` immediately before an exact `register_return` in the same block. The instruction records include the original addresses and bytes. That write clears X0 bits 63–32 at the observed return. A write to the 64-bit slice supplies no such witness by itself.

To describe every recorded exit, check the reachability and completeness of the IR and look for a witness at each reachable return. A return reached without a witness, an unresolved exit, or a tail call keeps the function-wide claim open. The pinned `ssa` document separately reports the calling convention and return and tail-call counts. These facts describe machine behavior. The original source declaration, typedef, and signedness can remain unknown.

If a decompilation reports `macho_cleanup_available`, pass its decompilation artifact ID to `read-semantic-document` with `macho_cleanup`. The document traces action-zero AArch64 Mach-O landing pads from unknown entry register and memory values. It carries original LSDA rows, instruction addresses and bytes, direct branch targets, and the X0–X7 values at modeled calls. Schema 2 also carries symbolic immediate-offset memory accesses and any base writeback. A `memory_read_result` refers to the value assigned by the named load in the current trace. A signed load to W extends to 32 bits and clears the upper half of X. Follow `next_offset` and assemble the verified JSON from its base64 pages. The status remains partial because landing-pad selection, memory contents, and callee effects remain unresolved.

Schema 3 can end a trace segment with `conditional_branch`. The stop records the original word, the value and test, and the `taken` and `fallthrough` segments. Those paths inherit the preceding steps and the corresponding branch condition. Each path has an explicit stop, including `infeasible_branch` when a constant rules it out and `branch_depth_limit` when nesting is capped.

## Work from Ghidra and IDA

```text
zword interop-import <path-or-id> <file> [--format idc|map|ghidra_xml|symbols|csv] [--dry-run] [--types apply|text]
        [--image-base HEX] [--on-conflict keep|overwrite] [--allow-other-binary] [--keep-observed] [--by user|agent]
zword interop-export <path-or-id> --format idapython|ghidra_script|map|symbols|csv [--out FILE]
```

`interop-import` reads a Ghidra XML export, an IDA `.idc` or `.map`, an `nm`-style list or CSV into the binary's saved annotations as one revision. It executes nothing it reads and reads no project database. The reply states the address move from the file's image base to zword's (`addresses`), checks that the file belongs to the binary (`verification`; a file of another binary is `rejected`), and counts what was read, written and skipped with examples. Every entry carries the author `import:<format>:<first 16 hex digits of the file's SHA-256>`, and answers show it: an imported name or comment has `name_source` or `comment_source: "imported"` with `name_origin` or `comment_origin`, so it differs from one typed with `annotate` and from anything zword observed or inferred.

With `--types apply` (the default), a function prototype whose every type is known is also saved as a `type.function_signature` with `source: "imported"`, `from` and `origin` (format and file SHA-256), and `decompile` applies it at read time like a declared signature. A type name is known when the saved types or the built-in library define it, when it is one of Ghidra's fixed-size scalar names (`uint`, `longlong`, `undefined8`), or when the file defines it as a typedef or structure; those typedefs are saved with the same source. Every other prototype stays text (`interop.prototype`) and is counted under `skipped`: `type_unknown`, `type_unparsed`, `type_placeholder` (only `undefined` types), `type_no_function` (zword has no function there), or `type_kept` (the function has a declared or debug-info signature, which an import never replaces). `types.prototypes` in the reply gives `stated`, `promoted` and `kept_as_text`. `--types text` promotes nothing.

`interop-export` renders the annotations as a Ghidra Java script, an IDAPython script, a map, a symbol list or CSV. Types with `source: "imported"` are not written in zword's rendering; the text the other tool stated goes back instead. The IDA formats are tested as text only; IDA was not run. [Coming from Ghidra or IDA](coming-from-ghidra.md) explains the exchange workflow.

## Build

```text
cargo build --release
cargo test
```

zword is implemented in Rust. File inputs are treated as untrusted, and analysis must enforce explicit resource limits.

## Local release candidates

The [beta quickstart](quickstart.md) covers checksum verification, installation, and a complete MCP session using the portable Windows and Linux x86-64 archives.

To create an archive, build `zword` and `zword-mcp` for one host. The notice generator needs Python 3 and the `rust-docs` component for the Rust toolchain that built the executables. Generate the notices with that toolchain active and the same checkout, lockfile, Rust target, and Cargo features. Run the packer from that checkout and use the beta label associated with the build. For a default-feature Linux x86-64 build, run the following commands.

```text
rustup component add rust-docs
python3 scripts/generate-third-party-notices.py --target x86_64-unknown-linux-gnu --output target/release/THIRD-PARTY-NOTICES.txt
cargo run --locked --release --bin zword-release -- --target linux-x86_64 --bin-dir target/release --out-dir target/dist --label beta.2 --third-party-notices target/release/THIRD-PARTY-NOTICES.txt
```

For Windows x86-64, use `python` and the Rust target that built the executables (`x86_64-pc-windows-msvc` or `x86_64-pc-windows-gnu`) with the generator. Pass `--target windows-x86_64` to the packer. The packer checks the binary headers, the GNU symbol requirements of Linux dynamic builds, and the target and lockfile recorded in the notices. It records `LICENSE` and `THIRD-PARTY-NOTICES.txt` in the internal manifest and checksums, writes fixed ZIP metadata, and emits the archive with its SHA-256 sidecar in a new candidate directory.

## MCP headless mode

`zword-mcp setup` adds a stdio entry for this server to the Claude Code, Claude Desktop and Cursor configurations it finds, creating a store and an import root; `--print` is a dry run, and an existing entry is replaced only with `--force`. See the [one-step setup](quickstart-agents.md#one-step-setup).

Build and run the shared local server:

```text
cargo run --release --bin zword-mcp -- --listen 127.0.0.1:8765 --jobs 6 --sweep-jobs 5 --store .zword --import-root /path/to/artifacts
```

Point each local agent at `http://127.0.0.1:8765/mcp` using Streamable HTTP, with the header `Authorization: Bearer TOKEN`. The server prints a new token to standard error at start-up. To choose it, set `ZWORD_MCP_HTTP_TOKEN`, or on Unix put 32 to 512 printable characters in a regular file with no group or other access (for example, `chmod 600 FILE`) and pass `--http-token-file FILE`. Windows token files are currently refused because their ACLs are not verified; use the environment variable or a generated token there. A request without the token is answered 401; a request with a foreign `Origin` (a web page) or another `Host` is answered 403. The agents share one content-addressed store and can reuse the same binary, graph, and decompilation IDs. The server coalesces identical in-flight analysis, decompilation, and sweep preparation requests. The HTTP listener accepts loopback addresses only.

Server options that decide what clients may do (all off or empty by default; a client cannot change them):

| Option | Effect |
| --- | --- |
| `--import-root DIR` | Clients can open files under `DIR` by path. Repeat it for several directories (for example the samples and a directory of extracted members): a path is admitted when it resolves inside any of them, tried in the order given, each with the same confinement rules (no `..` out of a root, no link out of it, also not into another root), and a refusal names every root. Without it no tool opens a file by path (binary IDs of the store still work). Everything under every root is readable and searchable by every client: give directories that hold only the files to analyse. The store is never readable through any of them. There is deliberately no per-call way to admit another path: an agent's arguments can be steered by text inside a sample, so only the operator's command line widens what is readable. |
| `--enable-debugger` | Turns the `debug_*` tools on. They run, modify and kill live processes. |
| `--debug-profile NAME=JSON-ARRAY` | A debug server command clients may start by `NAME`, for example `gdb=["/usr/bin/gdbserver","-","/abs/samples/prog"]`: the exact argument vector, an absolute program (checked at start-up, `PATH` is never searched), no shell, a minimal environment. Repeatable; `--debug-profiles-file FILE` reads a JSON object of them. The old `ZWORD_DEBUG_COMMANDS` variable is ignored and a `pipe` argument is refused. |
| `--debug-socket-dir DIR` | The one directory whose Unix-domain sockets `debug_open` may connect to, by file name. |
| `--patch-output-dir DIR` | Turns `patch_write` on. Patched copies are new files in `DIR` only (outside the store, not a dot-directory), mode 0600, named by a plain file name. On Windows the experimental writer's variable is needed as well. |
| `--http-token-file FILE` | On Unix, read the bearer token of `--listen` from a regular file with no group or other access. Currently refused on Windows; use `ZWORD_MCP_HTTP_TOKEN` or the generated token. |
| `--hydrate-received` | Linux: a bootstrap wrapper at `--store` that this installation made is a writable native store; one whose capsule it did not produce is served read-only, with the capsule readers only and no import root. This option hydrates a received wrapper into a writable store instead (its records stay labelled received). `--activate-bootstrap` is the old spelling. The command line uses `ZWORD_HYDRATE_RECEIVED=1` for the same choice. |
| `--recompute-unauthenticated` | Serve no cached derived record (function index, graphs, pseudocode) from a store this installation did not write: they are computed again from the input bytes. With `ZWORD_FULL_VERIFY=1`, recommended for every store or capsule received from someone else. Replies from such a store carry `store_provenance` either way. |

Over HTTP the server answers each request on its own, so debugger connections belong to the server process (one per binary, shared by its clients) and stay open until `debug_close` or the server exits. The patch tools open inputs of at most 1 GiB.

One store is one trust domain: every client can read and change everything in it, and the `by` and `author` of an annotation are labels the caller chooses, not authentication. See `SECURITY.md`.

Set `--jobs` for the shared worker pool. Use `--sweep-jobs` for concurrent sweep slices or `--jobs-per-binary` for concurrent targeted analyses on different functions in a single binary. Sweep slices default to up to three and reserve one shared worker for other requests when `--jobs` exceeds one. Targeted analyses default to up to two per binary. Persisted reads have separate capacity. Concurrent requests for the same pinned graph or pseudocode page can share one verified read. For stdio transport, omit `--listen`.

Tool calls that may parse an input run in analysis worker processes, so a stack overflow, an allocation failure, a hang or a crash fails only that call (see [SECURITY.md](../SECURITY.md#analysis-worker-processes)). Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--workers N` | `--jobs` | Most worker processes: concurrent analysis calls. Each runs one call at a time. One starts with the server, the others when a call would otherwise wait. |
| `--worker-idle-secs S` | 120 | A worker beyond the first that is idle this long exits (not while a call or background job runs in it); 0 keeps every worker that started. |
| `--worker-memory-mb MB` | half of physical memory over the workers, 1024 to 4096 each | Memory limit per worker (Windows Job Object, Linux `RLIMIT_DATA` and cgroup v2 when delegated). On macOS this is a sampled soft bound, not a hard cap: the server checks each worker's physical footprint every 25 ms during a call (100 ms idle) and kills it once above the limit, so a worker can overshoot by what it allocates between samples. |
| `--worker-cpu-secs S` | 21600 | CPU time per worker over its life; 0 for none. |
| `--worker-stack-mb MB` | 32 | Stack of each analysis thread in a worker. |
| `--worker-deadline-secs PAIRS` | `read=300,analysis=900,long=3600` | Wall-clock deadline per call, by class; a call past it fails with reason `deadline` and its worker is replaced. `long` covers imports, sweeps, index builds, materialisation and diffs; `read` covers `read_*`, progress and job-status calls. |
| `--in-process` | off | Run every tool in the server process, as before. For debugging only. |

A worker's death returns `status: failed`, `error: worker_exited` and `reason` (`stack_overflow`, `out_of_memory`, `deadline`, `cpu_limit`, `malformed_reply`, `containment_unavailable` on macOS when a worker's memory cannot be sampled, `signal N`, `exit code N`) with the tool and the input digest. The server process keeps `debug_*`, `list_store` and `discover_tools`. HTTP sessions are scheduled fairly: a free worker goes to the waiting call of the session with the fewest calls on workers.

See [the agent workflow](agent-workflow.md) for tool ordering, pagination, and status rules.

The sweep-worker setting changes how much analysis can run concurrently and can change CPU, memory, and interactive latency. For a measured comparison, use a fresh store per configuration, hold the input and HTTP client count fixed, and compare wall time, process-tree CPU, peak memory, interactive latency, final sweep rows, and saved-result correctness. [Evidence status](../benchmarks/evidence-status.md)

Sweeps use ELF symbols and unwind indexes, PE64 exception directories, Mach-O function starts, and inferred call targets. Declared symbol sizes and names are discovery evidence. A sweep's `complete` count describes reachable traversal and modeled effects. Candidate confidence and unexplored ranges are reported separately. AArch64 lifting covers common scalar effects, SIMD bitwise logic, and supported single, pair, and whole-register list memory transfers. Supported CIL, JVM, Wasm, and DEX bytecode can also produce persisted pseudocode with explicit coverage. [Benchmark methods](benchmark-results.md) · [Evidence status](../benchmarks/evidence-status.md)

Call `preview_native_entry` with `{"path":"app.elf"}` to inspect the executable entry of a supported standalone ELF, PE, thin Mach-O, PS-X EXE, Xbox XBE, or GameCube/Wii DOL under the import root. The reply separates inferred pseudocode from observed file ranges, reports its coverage, and identifies the exact transient input by SHA-256. The preview defaults to 256 instructions and 64 returned lines. Use `import_artifact` and the durable function and sweep tools to produce reusable artifact pins.

Call `preview_native_function` with `{"path":"library.elf","address":"0x7110"}` to preview reachable code from a supplied preferred virtual address. The reply records the requested address, traversal coverage, boundary confidence, and verified source offsets, including for executable-only segments.

For a local Mach-O fileset, add `fileset_ordinal` to the addressed preview request. For an imported native snapshot or a selected fileset, Mach-O slice, or dyld image, provide its `binary_id` as the input selector. The reply's `sources` bind each reported `source_index` to the backing file digest.

Native call summaries preserve modeled callee-saved registers when the callee follows the inferred ABI and returns normally. Inferred call effects keep the decompilation partial. Saved IR records the assumption and SSA carries unknown definitions for tracked volatile registers, flags, and memory.

The native renderer structures verified branch diamonds and single-entry loops. It places SSA copies on their original incoming, merge, or back edges and preserves the source bytes for the controlling branches. Complex loops, shared-entry arms, and unresolved branches retain explicit CFG edges.

Saved native pseudocode lines can include inferred stack reads and writes relative to the entry stack pointer. Each record gives its width, displacement and SSA base definition. The existing memory state and source span remain available for verification.

Build a pinned reference index from the published graphs of any sweep. A target query returns direct calls, direct branches, and inferred jump table edges with their instruction bytes and graph pins. Overlapping graph evidence is retained per function. Pending candidates, indirect sites with or without table evidence, partial graphs, and unexplored bytes appear in the coverage summary.
