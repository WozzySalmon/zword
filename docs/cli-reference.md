# zword command and feature reference

This is the detailed command reference and per-format behaviour that used to be in the README. For a first introduction, read the [README](../README.md) and the [agent quickstart](quickstart-agents.md).

## Current commands

```text
zword inspect <path> [--offset N] [--limit N]
zword i64-inspect <path | binary-id --store DIR> [--section ranges|flags|records|functions|names|types] [--offset N] [--limit N]
zword dyld-image <binary-id> <image-index> [--subcache BINARY_ID]... [--store DIR]
zword dyld-select <binary-id> <image-index> [--subcache BINARY_ID]... [--store DIR]
zword fileset-image <binary-id> <ordinal> [--store DIR]
zword fileset-select <binary-id> <ordinal> [--store DIR]
zword fileset-bytes <binary-id> <ordinal> <segment-index> [--store DIR] [--offset N] [--limit N]
zword macho-slice-select <universal-binary-id> <slice-index> [--store DIR]
zword define-function <binary-or-path> (--address 0xADDRESS [--name NAME] | --from FILE) [--remove] [--by user|agent] [--author TEXT] [--store DIR]
zword remove-function-definition <binary-or-path> (--address 0xADDRESS | --from FILE) [--store DIR]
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
zword read <binary-id> 0xADDRESS [--store DIR] [--offset N] [--limit N] [--call-target-offset N] [--artifact-id ID]
zword sweep-prepare <binary-id> [--store DIR] [--max-candidates N]
zword sweep-run <binary-id> <sweep-id> [--store DIR] [--max-candidates N]
zword sweep-export <file-or-binary-id> --output FILE [--store DIR] [--workers N]
zword sweep-progress <binary-id> <sweep-id> [--store DIR]
zword sweep-page <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword sweep-integrity <binary-id> <sweep-id> [--kind native|cil|dex|jvm|wasm] [--store DIR] [--offset N] [--limit N]
zword sweep-ranges <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword sweep-inline-data <binary-id> <sweep-id> [--store DIR] [--offset N] [--limit N]
zword xref-build <binary-id> <sweep-id> [--include-data] [--max-graphs N] [--max-instructions N] [--max-references N] [--store DIR]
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

Commands write JSON to stdout by default. `analyze` captures an immutable input and records a reachable disassembly graph for x86-64, AArch64, linked i386 ELF or PE, and linked little-endian ARM32 ELF in ARM or Thumb mode. `decompile-id` lifts a stored graph into IR and SSA and persists C-like pseudocode with byte and address provenance. Unsupported effects and uncertain function boundaries remain explicit. `sweep-prepare` discovers candidates and records unexplored executable ranges. Repeated `sweep-run` calls decompile bounded slices. Separate processes can claim different candidates concurrently and resume after restart. Stored graphs, pseudocode, and diagnostic pages use immutable artifact IDs.

When a verified i386 ELF leaf might read an [incoming stack word](pseudocode-semantics.md#incoming-stack-words-in-i386-elf) at `[esp+4]`, `decompile-id` and the MCP tool `decompile_function` need symbol evidence from the snapshot, even if no words ultimately get names. If only the graph is available, the request fails. Restore the snapshot and retry. A verified cached decompilation for the same graph and profile remains readable without the snapshot.

For ARM32 ELF graphs with a known instruction mode, new analyses that use ARM argument evidence need the image to determine how floating-point arguments are passed. If Zword has neither a cached answer nor the required image metadata, restore the snapshot and retry. A sweep leaves that candidate pending for retry. A saved answer with the matching pin remains readable offline.

`read` has two independent cursors. Pass `next_offset` to `--offset` for blocks and `next_call_target_offset` to `--call-target-offset` for up to 1,024 more call targets. Both start at zero. Use the same `--artifact-id` on every continuation. If only targets remain, set `--offset` to `block_count` to omit blocks.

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

New CIL sweeps use `cil_pseudocode-v5`. The renderer keeps metadata names that could look like statements or comments out of code operands. An array type includes all its dimensions when they fit the display budget. A type that cannot be rendered falls back to its metadata token. Earlier CIL plans retain their original rendering.

For dyld caches, `dyld-image` reports the selected embedded Mach-O header, command headers, and verified segment and section backing. Use `dyld-select` for a binary ID that analyzes a selected image at its original virtual addresses across verified cache files.

For universal Mach-O, `macho-slice-select` and the `select_macho_slice` MCP tool create an 80-byte view backed by the imported universal binary. Use the view ID for targeted analysis and sweeps at the original virtual addresses. `macho-slice-bytes` and `read_macho_slice_bytes` return bounded pages with offsets into both the slice and the parent. Use `materialize-slice` when you need a standalone thin file.

A universal file (or its binary ID) given directly to `sweep-prepare`, `sweep-run`, `sweep-export`, `functions` or a one-call command is analyzed through one slice, and the reply's `image_selection` says which: `slice_index`, `architecture`, the view's `binary_id`, `selected_by` (`default` or `request`), and every slice with `cpu_type`, `cpu_subtype` and `analyzable` (`yes`, `no` with a `reason`, or `not_checked`). With no slice named, the default is the first slice that opens as a thin image in the order arm64e, arm64, x86_64, x86_64h, then the others in table order; the order does not depend on the host, so a file selects the same slice and the same results on every machine. Name a slice with `--image <architecture or index>` on a one-call command (MCP: `image`), or with `macho-slice-select` for the sweep and navigation commands. An arm64e.x1 slice (`cpu_subtype` 0x8000000c) is eligible in the fallback group when none of the four preferred architectures opens. A slice that the default search did not need to open is `not_checked`. A selected arm64e.x1 slice and a thin image of that subtype both use arm64e analysis with the x1 extensions (sweep v184). For arm64e.x1 cache images, see [dyld shared cache support](dyld-shared-cache.md).

`symbols` (MCP `read_symbols`) pages the ELF and Mach-O symbol tables. For a thin Mach-O image or a slice view, `--view imports` and `--view exports` also read the export trie, the chained fixups import table or bind opcodes, and the indirect symbol table, and join their entries by name: each row lists its `sources` with table, index and file offset, its weak, re-export and stub-and-resolver `flags`, and for an import the stub and pointer slots it is bound into (`bindings`). A damaged or unsupported table is a table `state` and a `partial` page, not a shorter list. [Agent workflow](agent-workflow.md) describes the fields.

For a clear ARMv7 Mach-O, an `armv7_macho_entry` record identifies the observed tagged entry and a verified Thumb interval. Pass its canonical `start` to `decompile` or `decompile-at` on the thin image or retained view. This route analyzes the bounded entry and records direct calls without following their off-window destinations. The result remains partial where ARMv7 Darwin arguments or ABI effects are unresolved. Use the canonical address and returned pins to reopen the graph and pseudocode.

For PE32 and PE32+ images, `pe-imports`, `pe-delay-imports`, and `pe-exports` page their respective tables with original file offsets. An export that is not a forwarder also gives its virtual address, `target_address`. For an ARM64X, ARM64EC or x86 CHPE hybrid image, `inspect` includes a `pe_hybrid` section containing the code map with each range's architecture (ARM64, ARM64EC, x64, x86) and file offset, the entry-point ranges, redirections, auxiliary IATs, the extra x64 runtime functions and the x64 view that the ARM64X dynamic relocations describe, with `partial_reasons` for rows that do not check. Sweeps of ARM64X images from profile v121, `analyze`, `decompile` and `instructions-at` decode each range with its own instruction set and label candidates with `code_architecture`. Delay imports include both the encoded lookup and address table values. Exports include aliases and forwarder strings. The managed `cil-control-flow` command pages transfers and target validation for one method.

For 16-bit NE images (Windows 3.x and OS/2 1.x), `inspect` reports the NE layout and the segment table. The module goes through the native pipeline with architecture `x86_16`: the entry point and segment offsets linearize to `(segment << 16) | offset` addresses, which `decompile` and the sweep commands accept. Far calls and jumps whose far pointer a relocation record patches go to the internal target, or name the import like a PE import (`KERNEL_ordinal_91`) with an `NE import` provenance comment. `xrefs` lists relocation-patched internal far pointers as data references. LE and LX stay unsupported. The [16-bit NE notes](ne-16bit.md) describe the addressing, the lifting rules and what stays unsupported.

Use `apfs-directory` to page catalog entries from the selected live APFS checkpoint. Pass a regular file's inode to `apfs-file-extents` to page verified catalog mappings or to `materialize-apfs-file` to stream its data fork to a content-addressed child. Extraction supports empty files and ordinary fragmented files up to 64 MiB. Encrypted, compressed, sparse, and shared forks have explicit unsupported states.

### Mach-O fileset members

For Mach-O filesets, `inspect` lists embedded images. Use `fileset-image` and `fileset-bytes` for original segment mappings and bytes. Use `fileset-select` to create a member-specific binary ID for the native analysis and sweep commands.

Starting with 0.2.4, selecting an ordinary arm64e member of an arm64e.x1 fileset uses the x1 decoder and gives that member a distinct `binary_id` (V2). This applies to `fileset-select`, one-call commands with `--kext` and `kernel-sweep`. All other fileset selections keep their V1 IDs, including members whose own headers declare arm64e.x1.

To resume an earlier plan, use the Zword version that prepared it and run `zword sweep-run <original-binary-id> <original-sweep-id>` in the same store. After upgrading, prepare a new sweep for the binary ID you want to analyze. Annotations and user-defined function starts stay under the original binary ID. Packages before 0.2.4 cannot open V2 views.

## Apple platform commands

```text
zword kernel <path> [--view summary|kexts|syscalls|mach-traps|mig|classes|names|find|pointer|callers] [--kext BUNDLE_ID] [--query TEXT] [--address 0xADDRESS] [--store DIR] [--offset N] [--limit N]
zword kernel-sweep <path> [--kext BUNDLE_ID]... [--workers N] [--time-budget S] [--store DIR]
zword dyld-cache <cache> <action> ...
zword firmware <operation> <input> ...
zword firmware inspect <flash.bin> --arch cortex-m --base <address>
zword firmware select <flash.bin> --arch cortex-m --base <address> [--store DIR]
zword firmware select <image.bin> --arch m68k|m68020 --base <address> [--entry <address>]... [--vectors] [--abi none|gcc] [--store DIR]
zword firmware select <megadrive.bin> [--abi none|gcc] [--store DIR]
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

For a raw Motorola 68000-family image, pass `--arch m68k` (or `m68020`) with the
address of the file's first byte, and name its code with `--entry` or, when the
image starts with the exception vector table, `--vectors`. A Sega Mega Drive or
Genesis ROM is recognized by the `SEGA` text at offset 0x100 and needs no
options. `--abi gcc` reads calls and returns under GCC's convention (stack
arguments, result in D0, D2-D7 and A2-A6 preserved); the default, `none`,
assumes nothing and names every value a function leaves outside D0. See
[Motorola 68000 family](m68k.md) for what is supported.

`kernel` reads an IM4P, raw or fileset kernelcache and answers about its kexts, system calls, Mach traps, MIG routines, IOKit classes and vtables, fixed-up pointers and callers across kexts; names derived from tables and vtables are labelled inferred with their source. `kernel-sweep` runs resumable per-kext sweeps. `dyld-cache` reads a split dyld shared cache (subcaches and `.symbols`, slide info v1-v5, cross-image stubs, ObjC tables) and `select` returns a cache-aware image view. `firmware` handles iBoot, SecureROM, SEP, DeviceTree, trust caches and IM4M, with an inferred load base and its evidence; `decrypt` needs a user-supplied IV and key. `apple` reads IPSW and OTA components, APFS OS volumes (sealed, snapshots, firmlinks, compressed, sparse and cloned files), pbzx, xz, Apple Archive and AEA containers and RTKit firmware; AEA profile 1 is decrypted only with `--aea-key` or `--aea-private-key`. Run `zword <command> --help` for each command's operations and options. The MCP tools are `kernelcache`, `kernelcache_select_kext`, `dyld_cache`, `apple_firmware` and `apple_platform`.

## One-call questions

These commands answer a question about a native binary from a file path or a binary ID alone. A path is imported on first use, and no sweep is needed:

```text
zword find-function <path-or-id> <name> [--contains] [--ignore-case] [--detail brief|full]
zword function-at <path-or-id> <address> [--detail brief|full]
zword function-coverage <path-or-id>
zword decompile <path-or-id> (<name-or-0xaddress> | --entry | --export NAME) [--text | --evidence | --emit-c] [--max-bytes N] [--offset N] [--detail brief|full]
zword xrefs <path-or-id> <name-or-0xaddress> [--detail brief|full]
zword callers <path-or-id> <name-or-0xaddress> [--detail brief|full]
zword callees <path-or-id> <name-or-0xaddress> [--detail brief|full]
zword find-string <path-or-id> <text> [--exact] [--ignore-case] [--detail brief|full]
zword prepare <path-or-id> [--wait] [--no-strings]
```

The seven question commands print a brief answer by default: the whole answer, its `status`, `partial` (the incomplete sources of a partial answer), `inferred` (the keys whose content is inferred), and `binary_id` when the target was a path. `--detail full` prints the same answer with its provenance: index summaries and IDs, artifact pins, coverage, function extents and evidence, every call or string site, the `input` record of a path, and the notes. Every key of a brief answer has the same value in the full answer. `decompile --text` prints the pseudocode alone either way. The CLI also offers [C export](#export-one-native-function-as-c). See [brief and full answers](agent-workflow.md#brief-and-full-answers).

On a linked i386 ELF, `zword decompile sample.elf probe --text` can show `uint32_t stack_4` for the word four bytes above ESP at entry. If you saved a prototype, zword withholds it because the words may not correspond to its parameters, even when the counts match. The JSON reply for the page containing the header then reports `status: "partial"` and gives the reason in `types.signature.withheld`. Use `--no-types` to see the underlying decompilation.

Each command prepares what it needs inside the call: a function index from discovery and the image's name tables, a quick reference index from one linear decode of the indexed functions, and a string index. Preparation checks `--budget-ms` (default 2000) between stages; a stage already started can finish after the budget, so this is not a strict wall-clock deadline. A result with `status: "preparing"` carries a progress fraction and is continued by running the same command again. `decompile` returns the whole function, and pages only when it exceeds `--max-bytes`. Function starts found by decoding, extents without a declared size, and reference rows are inferred, and results say which is which. The MCP tools `find_function`, `function_at`, `decompile`, `xrefs`, `callers`, `callees`, and `find_string` are the same operations. On a kernelcache, `--kext BUNDLE_ID` answers for one kext; on a dyld shared cache path, `--image` answers for one cached image by index, install name or basename (the two cannot be combined). See [the agent workflow](agent-workflow.md#one-call-tools).

`find-function` prints its rows in `matches`, which was called `functions` before. Each row has a `kind`, a `section` (or `null` when the header tables name none), and `decompilable`, plus `decompilable_reason` when that is false. `kind` is one of four values:

- `function`: a function start in the function index.
- `import_thunk`: a stub or PLT entry that jumps through an import slot. An ELF x86-64 PLT stub is also a `function` row named `<symbol>@plt`: `find-function memcpy` lists the slot and the stub, and `find-function memcpy@plt` the stub.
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

## Export one native function as C

Use `--emit-c` to save inferred C for inspection. The second command shows the supporting instruction bytes, coverage and artifact IDs in JSON.

```sh
zword decompile samples/app.elf main --emit-c > main.inferred.c
zword decompile samples/app.elf main --detail full --evidence
```

Select a function by name or address, the image entry with `--entry`, or a PE export with `--export NAME`. The function's graph must use `x86_64`, `i386`, `arm` (including Thumb), `aarch64` or `aarch64_ilp32`. This CLI option leaves saved pseudocode, sweep exports and MCP replies unchanged.

- The entire function must fit one page. Leave `--offset` at zero. With `--emit-c`, `--max-bytes` defaults to its maximum of `1048576` (1 MiB of pseudocode, before the header). Even a single line must fit the chosen limit. For larger functions, omit `--emit-c` and follow `next_offset` in JSON.
- Check the exit code before using redirected output. Exit 0 can still mean partial analysis. Read both `status` and `analysis_status` in the [opening comment](pseudocode-semantics.md#c-export). To inspect unresolved effects, pass `binary_id`, `address` and `decompilation.artifact_id` from the full JSON reply to `zword read-decompilation-diagnostics`.
- If `types.pointer_steps.unresolved` in the full JSON reply lists any steps, export stops. C scales pointer offsets by element size, so a step left in bytes could change the address. Try `--emit-c --no-types` to export the underlying text without applied types.
- Keep each export in a separate C file. The header can define macros for [inferred addresses](pseudocode-semantics.md#c-export) such as `&g_3000`. The macros remain in effect after the function. They supply no storage or relocation information.
- Warnings and errors go to stderr. On `preparing`, repeat the command or increase `--budget-ms`. The exporter checks for truncated text, unsupported syntax and failed or unsupported analysis before writing any C. A write error can leave a partial file.

Treat the output as untrusted text. Keep it out of automatic builds. It may fail to compile on its own or behave differently from the original program.

## Defining function starts

`define-function` makes addresses you know to be function starts (from a symbol list another tool trusts, for example) into functions of the binary. `--from FILE` reads up to 4,096 starts: a JSON array of `{"address": "0x...", "name": "..."}` objects or address strings, or text with one `address [name]` per line (tab- or space-separated, `#` starts a comment). Each address is checked against the image: inside an executable segment and the code discovery reads, aligned for the architecture (on ARM32 bit 0 selects a Thumb start), and not inside a decoded instruction of an indexed function. A refused entry is listed under `refused` with its reason; the others are saved together. A start on a known function's decoded body or inside its declared extent is listed under `inside_function` (a conflict) and becomes a start without shortening that function; one that only an inferred next-start extent held is listed under `follows_function`. The starts are saved with the binary's annotations (`zword annotations <target> --kind function_definition` lists them), seed discovery, and appear in `function-at`, `find-function`, `decompile` and new sweeps with `confidence: "user"` and evidence `user_definition`. The function index is rebuilt on its next use; run `sweep-prepare` for a sweep that includes them. `remove-function-definition` (or `define-function --remove`) deletes definitions. When every entry is refused, the reply's status is `failed` and the command exits 1.

`annotations <target>` lists the saved annotations with `--kind`, `--query`, `--address`, `--key` and `--key-prefix` filters and `--offset`/`--limit` paging. `--key-prefix` matches the start of the key byte for byte, so `zword annotations <target> --kind note --key-prefix bookmark.` lists notes that use the desktop bookmark convention.

## Exit status

The table describes JSON output on stdout. Sweep commands print progress lines on stderr first. With `decompile --emit-c`, stdout carries only C. An export failure (including `preparing`) exits 1 with a diagnostic on stderr. Combining `--emit-c` with `--text` or `--evidence` is a command-line error (exit 2).

| Exit | Meaning |
| --- | --- |
| 0 | The command produced its answer. The top-level `status` may still be `partial` (bounded, or some code was not decoded), `preparing` (run the same command again), or another state the reply explains. |
| 1 | Nothing was produced. The document has `status` `error` (bad arguments, missing input, store failure), `failed`, `unsupported`, `read_only` or `stale`, and a `message`. |
| 2 | The argument parser rejected the command line; its message is on stderr. |

The analysis commands report a failure inside an answer with exit 1 as well: `sweep-prepare`, `sweep-run` (with or without `--all`) and `sweep-export` exit 1 when the sweep's `status` is `failed` or `unsupported`, which happens when discovery failed or found the input unsupported and left no function candidate (the reply then has a `message` with discovery's warnings), or when every candidate failed or was unsupported. `functions` exits 1 when its sweep's discovery left no candidate (`status` `failed` or `unsupported`). The one-call commands (`decompile`, `function-at`, `find-function`, `xrefs`, `callers`, `callees`, `find-string` and the others that take a target path or ID) exit 1 when their answer's `status` is `failed`, `unsupported` or `error`. A `partial` answer exits 0. Other listing commands print explicit `unsupported` or `partial` states with exit 0.

## Work from Ghidra and IDA

```text
zword interop-import <path-or-id> <file> [--format idc|map|ghidra_xml|symbols|csv] [--dry-run] [--types apply|text]
        [--image-base HEX] [--on-conflict keep|overwrite] [--allow-other-binary] [--keep-observed] [--by user|agent]
zword interop-export <path-or-id> --format idapython|ghidra_script|map|symbols|csv [--out FILE]
```

`interop-import` reads a Ghidra XML export, an IDA `.idc` or `.map`, an `nm`-style list or CSV into the binary's saved annotations as one revision. It executes nothing it reads and reads no project database. The reply states the address move from the file's image base to zword's (`addresses`), checks that the file belongs to the binary (`verification`; a file of another binary is `rejected`), and counts what was read, written and skipped with examples. Every entry carries the author `import:<format>:<first 16 hex digits of the file's SHA-256>`, and answers show it: an imported name or comment has `name_source` or `comment_source: "imported"` with `name_origin` or `comment_origin`, so it differs from one typed with `annotate` and from anything zword observed or inferred.

With `--types apply` (the default), a function prototype whose every type is known is also saved as a `type.function_signature` with `source: "imported"`, `from` and `origin` (format and file SHA-256), and `decompile` applies it at read time like a declared signature. A type name is known when the saved types or the built-in library define it, when it is one of Ghidra's fixed-size scalar names (`uint`, `longlong`, `undefined8`), or when the file defines it as a typedef or structure; those typedefs are saved with the same source. Every other prototype stays text (`interop.prototype`) and is counted under `skipped`: `type_unknown`, `type_unparsed`, `type_placeholder` (only `undefined` types), `type_no_function` (zword has no function there), or `type_kept` (the function has a declared or debug-info signature, which an import never replaces). `types.prototypes` in the reply gives `stated`, `promoted` and `kept_as_text`. `--types text` promotes nothing.

`interop-export` renders the annotations as a Ghidra Java script, an IDAPython script, a map, a symbol list or CSV. Types with `source: "imported"` are not written in zword's rendering; the text the other tool stated goes back instead. The IDA formats are tested as text only; IDA was not run. [Coming from Ghidra or IDA](coming-from-ghidra.md) explains the exchange workflow.

`i64-inspect` provides read-only access to a 64-bit IDA database (`.i64`, format 6). Its sections are `ranges` (default), `flags` per address, raw `records` of ID0, `functions` from the `$ funcs` netnode, `names` at mapped addresses, and local `types`. Rows report the database's claims. Given a path, Zword reads the file again on each call. With a binary ID and `--store`, Zword reads flags directly and caches a bounded prefix of each other section. Pages beyond the prefix come from the snapshot. Follow `next_offset` to continue. Pages hold at most 256 rows (`--limit`, default 100) and about 256 KiB. A section cut by a parser limit or missing rows is `partial` with `partial_reasons`. The MCP tool `i64_inspect` gives the same pages outside `core`. See [Coming from Ghidra or IDA](coming-from-ghidra.md#ida).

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

`zword-mcp setup` adds a stdio entry for this server to the Claude Code, Claude Desktop, Cursor, Pi, OpenCode and Antigravity configurations it finds, creating a store and an import root; `--print` is a dry run, and an existing entry is replaced only with `--force`. See the [one-step setup](quickstart-agents.md#one-step-setup).

Writable stdio servers publish a local session for same-user clients unless started with `--enable-debugger` or `--patch-output-dir`. The engine package includes the CLI and MCP server. A compatible desktop client is optional and must be installed separately. Use `--no-local-session` or set `ZWORD_MCP_NO_LOCAL_SESSION=1` to disable discovery and attachment. A desktop client can identify itself when it initializes its own stdio connection. Use `--session-role gui` or `--session-role agent` to override stdio role detection. A GUI that shows the binary-wide views `overview`, `search` and `bookmarks` declares them in its initialize capabilities as `experimental["zword/session"].views`; `show_in_gui` answers `unsupported` instead of sending such a view to a GUI that did not. See [the local session tools](agent-workflow.md#attaching-to-a-local-session).

Build and run the shared local server:

```text
cargo run --release --bin zword-mcp -- --listen 127.0.0.1:8765 --jobs 6 --sweep-jobs 5 --store .zword --import-root /path/to/artifacts
```

Point each local agent at `http://127.0.0.1:8765/mcp` using Streamable HTTP, with the header `Authorization: Bearer TOKEN`. The server prints a new token to standard error at start-up. To choose it, set `ZWORD_MCP_HTTP_TOKEN`, or on Unix put 32 to 512 printable characters in a regular file with no group or other access (for example, `chmod 600 FILE`) and pass `--http-token-file FILE`. Windows token files are currently refused because their ACLs are not verified; use the environment variable or a generated token there. A request without the token is answered 401; a request with an `Origin` header (a web page) or another `Host` is answered 403, unless the origin is one you named with `--cors-origin`. The agents share one content-addressed store and can reuse the same binary, graph, and decompilation IDs. The server coalesces identical in-flight analysis, decompilation, and sweep preparation requests. The HTTP listener accepts loopback addresses only.

Server options that decide what clients may do (all off or empty by default; a client cannot change them):

| Option | Effect |
| --- | --- |
| `--import-root DIR` | Clients can open files under `DIR` by path. Repeat it for several directories (for example the samples and a directory of extracted members): a path is admitted when it resolves inside any of them, tried in the order given, each with the same confinement rules (no `..` out of a root, no link out of it, also not into another root), and a refusal names every root. Without it no tool opens a file by path (binary IDs of the store still work). Everything under every root is readable and searchable by every client: give directories that hold only the files to analyse. The store is never readable through any of them. There is deliberately no per-call way to admit another path: an agent's arguments can be steered by text inside a sample, so only the operator's command line widens what is readable. |
| `--allow-path-open` | Trusted local use over stdio: tools open a file by an absolute path anywhere the server's user can read, without `--import-root` (which still works beside it; relative paths go to the roots). `ZWORD_MCP_ALLOW_PATH_OPEN=1` does the same; any other value of the variable is an error that names it. The server refuses to start with it and `--listen`, so it never applies to HTTP clients, and it turns local session attachment off (as `--enable-debugger` does), so no other same-user process reaches the user's files by attaching. Each path is walked from the root of its volume by the import-root rules, opened for that call only (no drive stays held, so a removable drive can be ejected). Only a regular file is admitted: no directory, device, FIFO or socket, no path whose walk crosses a directory on the device file system mounted at `/dev`, judged by the directory's device whatever the spelling (`/DEV/fd/7` on a case-insensitive macOS volume too), or that starts with `/dev` as spelled (on macOS `/dev/fd/N` would duplicate one of the server's own descriptors), and on Linux no file on, or directory crossed of, a kernel pseudo file system (proc, sysfs, fusectl, selinuxfs, smackfs, nfsd, securityfs, debugfs, tracefs, bpf, cgroup, cgroup2, configfs, efivarfs, pstore, devpts, mqueue, binfmt_misc, nsfs, resctrl, usbdevfs; FUSE mounts such as sshfs and the Flatpak document portal are admitted); on macOS and FreeBSD none on devfs, fdesc or procfs. On Unix a symbolic link resolves to its target, which must pass the same rules. On Windows only a local drive path (`C:\...` or `\\?\C:\...`) is accepted, never a device namespace (`\\.\`), `\\?\GLOBALROOT`, pipe or network path, and every reparse point on the way is refused, as in an import root: symbolic links, junctions and cloud placeholders, so files in OneDrive or iCloud Drive folders cannot be opened by path. This server's store, its private state directory with the installation key, and the user's default Zword state directory (when `ZWORD_STATE_DIR` chose another) stay unreadable; other stores are ordinary files. `--max-input-bytes` applies. Directories are listed only by `index_source_directory`, within an import root; the companion lookups of an opened file read its own directory, bounded and with the store excluded (a PE's PDB and MUI files, a dyld cache's subcaches). The server prints one line on standard error saying that path opens are unrestricted, and its instructions and the descriptions of tools that take a path say so. |
| `--enable-debugger` | Turns the `debug_*` tools on. They run, modify and kill live processes. |
| `--debug-profile NAME=JSON-ARRAY` | A debug server command clients may start by `NAME`, for example `gdb=["/usr/bin/gdbserver","-","/abs/samples/prog"]`: the exact argument vector, an absolute program (checked at start-up, `PATH` is never searched), no shell, a minimal environment. Repeatable; `--debug-profiles-file FILE` reads a JSON object of them. The old `ZWORD_DEBUG_COMMANDS` variable is ignored and a `pipe` argument is refused. |
| `--debug-socket-dir DIR` | The one directory whose Unix-domain sockets `debug_open` may connect to, by file name. |
| `--patch-output-dir DIR` | Turns `patch_write` on. Patched copies are new files in `DIR` only (outside the store, not a dot-directory), mode 0600, named by a plain file name. On Windows the experimental writer's variable is needed as well. |
| `--http-token-file FILE` | On Unix, read the bearer token of `--listen` from a regular file with no group or other access. Currently refused on Windows; use `ZWORD_MCP_HTTP_TOKEN` or the generated token. |
| `--cors-origin ORIGIN` | With `--listen`, let browser pages of this one origin call the server (CORS). Repeat it for more origins. `ORIGIN` is the exact text a browser sends as `Origin`: `https://host[:port]`, `http://localhost[:port]` (or `127.0.0.1`, `[::1]`; no other plain-http host), `moz-extension://ID` or `chrome-extension://ID`. There is no wildcard and no pattern; see [Browser clients](#browser-clients-cors). |
| `--hydrate-received` | Linux: a bootstrap wrapper at `--store` that this installation made is a writable native store; one whose capsule it did not produce is served read-only, with the capsule readers only and no import root. This option hydrates a received wrapper into a writable store instead (its records stay labelled received). `--activate-bootstrap` is the old spelling. The command line uses `ZWORD_HYDRATE_RECEIVED=1` for the same choice. |
| `--recompute-unauthenticated` | Serve no cached derived record (function index, graphs, pseudocode) from a store this installation did not write: they are computed again from the input bytes. With `ZWORD_FULL_VERIFY=1`, recommended for every store or capsule received from someone else. Replies from such a store carry `store_provenance` either way. |

Launch options for a host application that runs the server (defaults keep today's behaviour; each has an environment variable, and a value on the command line wins over it; a variable that is set but not a whole number in range is an error that names it):

| Option | Variable | Range | Default | Effect |
| --- | --- | --- | --- | --- |
| `--call-budget-ms N` | `ZWORD_MCP_CALL_BUDGET_MS` | 100 to 600000 | 2000 | The `budget_ms` of a call that passes none: how long the call waits for index preparation before it answers `preparing` (repeat the call to continue). It is not a hard timeout: a call whose indexes are ready, or one that decompiles, can run longer. A call's own `budget_ms` still wins. |
| `--max-output-bytes N` | `ZWORD_MCP_MAX_OUTPUT_BYTES` | 1024 to 3145728 | none (the 3 MiB MCP reply limit) | The most bytes of result text one answer carries. A tool that pages by `max_reply_bytes` is never asked for more and returns what fits with `next_offset` or `next_call`; any other answer that would exceed it is refused with `status` and `error` `output_limit_reached`, `max_output_bytes` and a message on how to ask for less. No JSON is cut. |
| `--idle-shutdown-secs N` | `ZWORD_MCP_IDLE_SHUTDOWN_SECS` | 0 to 604800 | 0 (off) | Stdio only (refused with `--listen` unless 0): exit with status 0 after `N` seconds with no `tools/call` in flight or `tools/list` (other requests such as `initialize`, `ping` and resource reads neither count nor keep it running), no background job (sweep job, index preparation) in the server or an analysis worker, and no attached owner-local client. Once it decides to exit the server starts no request: one that arrives then is answered `status` `unavailable`, `error` `server_closing`, `retryable` true with `retry_after_ms` 1000 (the server may still call the close off, or a new server serves the store); a request in flight is never cut short (the server then stays). |

`initialize` reports the effective values under `_meta["zword/launch"]` (`path_open` is `import_root_only` or `any_readable_file`, then `call_budget_ms`, `max_output_bytes` and `idle_shutdown_secs`), and the server instructions mention every value that differs from the default.

A tool that pages by reply bytes (it takes `max_reply_bytes`) keeps that bound for the whole result text, the labels the server adds (`untrusted_text`, `store_provenance`) included: the caller's `max_reply_bytes`, or 16384 when none is given, at most `--max-output-bytes`. When the caller or `--max-output-bytes` sets the bound, the tool is asked for it less the bytes of those labels, so it runs once; an answer still over the bound (or over 16384 when no budget was given) is asked again with a budget lowered by the excess, at most three times, and its `next_call` names the caller's bound again. A function graph page whose one block is larger is still returned alone up to 65536 bytes when no budget was given, as documented for those readers.

A stdio server ends when its client closes stdin. A sweep job running in an analysis worker (the default) stops when the worker sees the server go; one running in the server process (`--in-process`) is asked to stop at its next candidate boundary first. Either way the results it published stay in the store, and `start_sweep` with the same `sweep_id` resumes it.

Over HTTP the server answers each request on its own, so debugger connections belong to the server process (one per binary, shared by its clients) and stay open until `debug_close` or the server exits. The patch tools open inputs of at most 1 GiB.

### Browser clients (CORS)

By default the HTTP server answers no web page: every request with an `Origin` header gets 403 (also one that names the server's own address: Zword serves no pages, so no page has that origin legitimately), a browser's preflight (`OPTIONS`) gets no CORS answer, and no response carries an `Access-Control-*` header. A browser-based agent (a Firefox or Chromium extension, or a local page) therefore cannot connect until you name its origin:

```text
zword-mcp --listen 127.0.0.1:8765 --store .zword --import-root /path/to/artifacts \
  --cors-origin moz-extension://4f1b2c3d-5e6f-4a7b-8c9d-0e1f2a3b4c5d \
  --cors-origin http://localhost:3000
```

- **Exact match only.** The `Origin` header must equal a named origin byte for byte. `https://app.example` does not admit `https://app.example:8443`, `http://app.example`, `https://sub.app.example` or `https://APP.example`. Write the origin as the browser sends it: lower case, no trailing slash or path, and no default port (`:443` for `https`, `:80` for `http`). `*`, `any`, `null`, patterns and values in any other form are refused at start-up with the reason. So is a plain `http://` origin whose host is not `localhost`, `127.0.0.1` or `[::1]`: anyone on the network path can inject script into an http page of another host, and that script would hold the token, so such a page must be served over `https`. An extension's origin is its scheme and ID (Firefox: the "Internal UUID" on `about:debugging`, which differs per installation; Chromium: the extension ID).
- **What a named origin gets.** Its preflight is answered `204` with `Access-Control-Allow-Origin` (that origin, never `*`), `Access-Control-Allow-Methods: POST` (the only method the transport serves; `GET` and `DELETE` are answered `405`), `Access-Control-Allow-Headers` for `Authorization`, `Content-Type`, `Accept`, `Mcp-Session-Id`, `MCP-Protocol-Version`, `Last-Event-ID`, `Mcp-Method` and `Mcp-Name`, `Access-Control-Max-Age: 600` and `Connection: close` (and `Access-Control-Allow-Private-Network: true` when a Chromium browser asks for it with `Access-Control-Request-Private-Network`). Its other responses, streamed ones and the guard's own 401, 408 and 413 included, carry `Access-Control-Allow-Origin` and `Access-Control-Expose-Headers: Mcp-Session-Id`. While the option is set, every response has `Vary: Origin`. `Access-Control-Allow-Credentials` is never sent: the page sends the token itself in `Authorization`, and cookies play no part.
- **What stays as it was.** The bearer token is required on every request except the preflight, which browsers send without it and which never reaches the MCP service. `Host` must still name the server's loopback address and port, so a rebound DNS name is refused whatever its `Origin`. Every origin you did not name still gets 403 and no CORS header, so the browser shows its page nothing. Clients that send no `Origin` (every non-browser client) are unaffected.
- **The risk.** Every page and script of a named origin that has the token can do what any client of the server can: read and change the whole store, import every file under `--import-root`, and use the debugger or patch output if you enabled them. A script injected into that origin (XSS, a compromised dependency, another page served from the same host and port) is such a script. `http://localhost:PORT` names a port, not a program: it trusts whatever local process binds that port, now or after your development server exits. Name only origins you control, prefer an extension origin or an `https` origin over a local port, and keep the token out of pages you do not trust. Never put the server behind a proxy that rewrites `Origin` or `Host`.

One store is one trust domain: every client can read and change everything in it, and the `by` and `author` of an annotation are labels the caller chooses, not authentication. See `SECURITY.md`.

Set `--jobs` for the shared worker pool. Use `--sweep-jobs` for concurrent sweep slices or `--jobs-per-binary` for concurrent targeted analyses on different functions in a single binary. Sweep slices default to up to three and reserve one shared worker for other requests when `--jobs` exceeds one. Targeted analyses default to up to two per binary. Persisted reads have separate capacity. Concurrent requests for the same pinned graph or pseudocode page can share one verified read. For stdio transport, omit `--listen`.

Tool calls that may parse an input run in analysis worker processes, so a stack overflow, an allocation failure, a hang or a crash fails only that call (see [SECURITY.md](../SECURITY.md#analysis-worker-processes)). Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--workers N` | `--jobs` | Most worker processes: concurrent analysis calls. Each runs one call at a time. One starts with the server, the others when a call would otherwise wait. |
| `--worker-idle-secs S` | 120 | A worker beyond the first that is idle this long exits (not while a call or background job runs in it); 0 keeps every worker that started. |
| `--worker-memory-mb MB` | half of physical memory over the workers, 1024 to 4096 each | Memory limit per worker (Windows Job Object, Linux `RLIMIT_DATA`, and cgroup v2 `memory.max` when the memory controller is delegated, e.g. `systemd-run --scope -p Delegate=memory`; see SECURITY.md). On macOS this is a sampled soft bound, not a hard cap: the server checks each worker's physical footprint every 25 ms during a call (100 ms idle) and kills it once above the limit, so a worker can overshoot by what it allocates between samples. |
| `--worker-cpu-secs S` | 21600 | CPU time per worker over its life; 0 for none. |
| `--worker-stack-mb MB` | 32 | Stack of each analysis thread in a worker. |
| `--worker-deadline-secs PAIRS` | `read=300,analysis=900,long=3600` | Wall-clock deadline per call, by class; a call past it fails with reason `deadline` and its worker is replaced. `long` covers imports, sweeps, index builds, materialisation and diffs; `read` covers `read_*`, progress and job-status calls. |
| `--in-process` | off | Run every tool in the server process, as before. For debugging only. |

A worker's death returns `status: failed`, `error: worker_exited` and `reason` (`stack_overflow`, `out_of_memory`, `deadline`, `cpu_limit`, `malformed_reply`, `containment_unavailable` on macOS when a worker's memory cannot be sampled, `signal N`, `exit code N`) with the tool and the input digest. The server process keeps `debug_*`, `list_store` and `discover_tools`. HTTP sessions are scheduled fairly: a free worker goes to the waiting call of the session with the fewest calls on workers.

Paged tools take `max_reply_bytes` (1 KiB to 1.5 MiB, default 16 KiB) and return whole records. When the next record does not fit, the reply is a tool error (`isError: true`) with `status: "reply_budget_too_small"`, `rows_returned: 0`, `retry_offset` and `required_bytes`, and no rows and no `next_offset`: retry at `retry_offset` with at least `required_bytes`. It is never an empty last page. With no budget given, `read_pinned_function` and `read_function` return one basic block larger than 16 KiB alone, up to 64 KiB.

`store_provenance` on a reply marks a store whose records this installation cannot authenticate. `reason: "no_installation_key"` means Zword could not read its installation key: its per-user state folder (`%LOCALAPPDATA%\zword`, or `ZWORD_STATE_DIR`) failed the check that only you can read it, and the refusal is printed on standard error at start-up. Without the key no store can be recognised as this installation's, including one it wrote; see [install.md](install.md#windows-when-zword-refuses-a-folder).

See [the agent workflow](agent-workflow.md) for tool ordering, pagination, and status rules.

The sweep-worker setting changes how much analysis can run concurrently and can change CPU, memory, and interactive latency. For a measured comparison, use a fresh store per configuration, hold the input and HTTP client count fixed, and compare wall time, process-tree CPU, peak memory, interactive latency, final sweep rows, and saved-result correctness. [Evidence status](../benchmarks/evidence-status.md)

Sweeps use ELF symbols and unwind indexes, PE64 exception directories, Mach-O function starts, and inferred call targets. Declared symbol sizes and names are discovery evidence. A sweep's `complete` count describes reachable traversal and modeled effects. Candidate confidence and unexplored ranges are reported separately. AArch64 lifting covers common scalar effects, SIMD bitwise logic, and supported single, pair, and whole-register list memory transfers. Supported CIL, JVM, Wasm, and DEX bytecode can also produce persisted pseudocode with explicit coverage. [Benchmark methods](benchmark-results.md) · [Evidence status](../benchmarks/evidence-status.md)

Call `preview_native_entry` with `{"path":"app.elf"}` to inspect the executable entry of a supported standalone ELF, PE, thin Mach-O, PS-X EXE, Xbox XBE, or GameCube/Wii DOL under the import root. The reply separates inferred pseudocode from observed file ranges, reports its coverage, and identifies the exact transient input by SHA-256. The preview defaults to 256 instructions and 64 returned lines. Use `import_artifact` and the durable function and sweep tools to produce reusable artifact pins.

Call `preview_native_function` with `{"path":"library.elf","address":"0x7110"}` to preview reachable code from a supplied preferred virtual address. The reply records the requested address, traversal coverage, boundary confidence, and verified source offsets, including for executable-only segments.

For a local Mach-O fileset, add `fileset_ordinal` to the addressed preview request. For an imported native snapshot or a selected fileset, Mach-O slice, or dyld image, provide its `binary_id` as the input selector. The reply's `sources` bind each reported `source_index` to the backing file digest.

Native call summaries preserve modeled callee-saved registers when the callee follows the inferred ABI and returns normally. Inferred call effects keep the decompilation partial. Saved IR records the assumption and SSA carries unknown definitions for tracked volatile registers, flags, and memory.

The native renderer structures verified branch diamonds and single-entry loops. It places SSA copies on their original incoming, merge, or back edges and preserves the source bytes for the controlling branches. Complex loops, shared-entry arms, and unresolved branches retain explicit CFG edges.

Saved native pseudocode lines can include inferred stack reads and writes relative to the entry stack pointer. Each record gives its width, displacement and SSA base definition. The existing memory state and source span remain available for verification.

Build a pinned reference index from the published graphs of any sweep. A target query returns direct calls, direct branches, and inferred jump table edges with their instruction bytes and graph pins. Overlapping graph evidence is retained per function. Pending candidates, indirect sites with or without table evidence, partial graphs, and unexplored bytes appear in the coverage summary. `xref-to` takes the index ID that `xref-build` prints. The quick reference index that `xrefs` and `find-string` report (kind `quick_decode_scan`) is a different index: query it with `xrefs`. An ID with no reference index for the binary is refused with a message that says so.

One index holds a bounded number of function graphs, instructions and reference rows. A build that reaches a bound stops there: its status is `partial`, `coverage.budget_limited` is true, and `coverage.limit_hit` names the bound (`limit` is `graphs`, `instructions` or `references`), its `value` in that build, the `cli_option` and `mcp_parameter` that raise it, and the `hard_cap` the option accepts. Build again with the named option to index the rest; the graphs are read from the store, so the sweep is not run again.

| Option | Default | Largest value |
| --- | --- | --- |
| `--max-graphs` | 262,144 | 1,048,576 |
| `--max-instructions` | 16,000,000 | 256,000,000 |
| `--max-references` | 4,194,304 | 33,554,432 |

A value of 0 or above the largest value is refused. Without these options a build indexes what it did before; the one difference is that a build that stops at a default bound now carries `limit_hit` (and so has a new index ID).

Cost of raising the bounds:

- **Time.** A build reads every graph it indexes, one at a time. The instruction bound limits that work and nothing else.
- **Memory.** While it reads graphs a build holds one graph and at most 262,144 rows to sort. What grows with the bounds is the index's manifest (one entry per graph, one per 256 rows), which the end of a build and every `xref-to` hold whole: about 75 MB of memory at the default bounds and about 300 MB at the largest values (a manifest of up to 140 MB, plus its parsed form). `strings-xrefs` opens its index once per call, not once per string.
- **Disk.** 37 bytes a row plus the manifest: at most 190 MB at the default bounds and 1.4 GB at the largest values. A build writes the rows twice, so it needs up to twice that free while it runs.

An index above the default bounds is not read by 0.2.3 or earlier.

Builds of one binary's reference indexes run one at a time, across processes; a second build waits for the first. Each bound value is an index of its own, so a store keeps at most two indexes of one sweep and kind (with or without `--include-data`): the one that stopped at no bound, and the most recent one that stopped at a bound. A build that stops at a bound removes the earlier indexes that stopped at one, whichever bound and value they used; a build that stops at no bound removes every earlier index of its sweep and kind. The new index is written and synced before the old ones are removed. A request already reading a removed index finishes; an index ID from a replaced build is afterwards refused with a message that says so: use the ID the newer build printed (`zword catalog`, `list_store`). `strings-xrefs` (`find_string_references`) without `--reference-index-id` chooses again when a build replaces the index it chose before it could open it.

A `zword-mcp` server accepts `max_graphs`, `max_instructions` and `max_references` from its clients only up to a ceiling its operator sets with `--xref-max-graphs N`, `--xref-max-instructions N` and `--xref-max-references N` (each from the default to the largest value above). The ceiling defaults to the default bounds, so on a shared server no client can start a build larger than before unless the operator allows it. A request above the ceiling is refused with a message that names the server option. The `zword` command line has no ceiling.

`coverage.partial_graphs` counts the indexed functions whose own stored graph is partial (for example a function with an indirect jump that has no table, or with exception metadata that is not fully read). It is a property of each graph in the sweep and does not depend on the bounds: the function a bound stops at is not indexed and not counted. Read a function's graph (`analyze-id`) to see the warnings that say why it is partial.
