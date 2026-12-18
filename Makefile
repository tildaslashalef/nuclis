# nuclis task runner: thin wrappers around `zig build`. Run `make help`.
#
# Variables (override on the command line, e.g. `make shot MODEL=/x.gguf`):
#   MODEL     GGUF path for shot and trace (default: the pinned artifact)
#   OPT       Zig optimize mode for build and GPU targets (ReleaseSafe)
#   BACKEND   cpu | metal for shot (metal)
#   PROMPT    prompt text for trace
#   ARGS      extra arguments, passed through by every target that runs something
#   PREFIX    install root for `make install` ($(HOME)/.local: the binary goes to $(PREFIX)/bin)
#   NAME      verify: which gates (a name or a glob)
#   MODE      trace: `capture` for a .gputrace instead of a Metal System Trace
#   V         release: the version
#   TARGET    fuzz: the fuzz target (without it, the list); SECONDS its budget
#   BASE      verify: the revision to compare against (HEAD)
#   LINUX_OPT, LINUX_PREFIX  build-linux: the optimize mode (Debug) and the install prefix

ZIG      ?= zig
# The main checkout, whose global Zig cache and downloads its worktrees share.
MAIN_ROOT := $(abspath $(dir $(shell git rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo .git)))
# `zig build` reads the global cache location from the environment only.
export ZIG_GLOBAL_CACHE_DIR ?= $(MAIN_ROOT)/.zig-cache/global
OPT      ?= ReleaseSafe
MODEL    ?= $(HOME)/.nuclis/models/unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf
BACKEND  ?= metal
PROMPT   ?= Write a Zig function that reverses a string.
ARGS     ?=
PREFIX   ?= $(HOME)/.local
BIN      := ./zig-out/bin/nuclis
VERIFY   := ./zig-out/bin/nuclis-verify
BENCH    := ./zig-out/bin/nuclis-bench
# The Linux build: CPU only, x86-64 with AVX2 and glibc 2.35 or newer.
LINUX_TARGET := x86_64-linux-gnu.2.35
LINUX_CPU    := x86_64_v3
LINUX_OPT    ?= Debug
LINUX_PREFIX ?= .zig-cache/linux
METAL    := -Dmetal=true -Doptimize=$(OPT)
# Every Zig source tree, named so `fmt` never walks into .worktrees/.
ZIG_SOURCES := build.zig build.zig.zon cli/ inference/ huggingface/ term/ app/ agent/ server/ verify/ bench/ fixtures/
# The Python scripts' tools, pinned and fetched by uv (pyproject.toml).
RUFF    := uvx ruff@0.14.11
PYRIGHT := uvx basedpyright@1.40.1
BASE    ?= HEAD
TEST_LINUX := $(MAIN_ROOT)/scripts/local/test-linux.sh
# Xcode Instruments and the Metal debugger, reached per process (AGENTS.md §
# Local toolchain); output stays under .zig-cache/trace.
XCODE_DEV   ?= /Applications/Xcode.app/Contents/Developer
TRACE_OUT   ?= .zig-cache/trace/bench.trace
CAPTURE_OUT ?= .zig-cache/trace/decode.gputrace
RUN  ?=
MODE ?=
# The facts the generated blocks render from are collected with a Debug build
# in its own prefix, so ./zig-out keeps this machine's binary.
DOCS_BIN := .zig-cache/docs-facts/bin/nuclis

.DEFAULT_GOAL := build
.PHONY: help _build build build-linux install fmt watch check check-gpu verify verify-all test-linux fuzz bench shot trace gen release-draft release clean distclean

help: ## Show this help
	@awk 'BEGIN{FS=":.*##"} /^[a-zA-Z_-]+:.*##/{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}' $(MAKEFILE_LIST)
	@echo; echo "Variables: MODEL OPT BACKEND PROMPT ARGS PREFIX NAME MODE V TARGET BASE LINUX_OPT LINUX_PREFIX  (see Makefile header)"

# ---- build -----------------------------------------------------------------

_build:
	$(ZIG) build -Doptimize=$(OPT)

build: ## Release build (Metal is on by default on Apple Silicon)
	$(ZIG) build -Doptimize=$(OPT) $(ARGS)

# Into its own prefix so ./zig-out keeps this machine's binary.
build-linux: ## Cross-compile the CPU-only Linux build into $(LINUX_PREFIX) (compiles only; make test-linux runs its tests)
	$(ZIG) build -Dmetal=false -Doptimize=$(LINUX_OPT) -Dtarget=$(LINUX_TARGET) -Dcpu=$(LINUX_CPU) --prefix $(LINUX_PREFIX) $(ARGS)

# The old binary is removed before the copy, never overwritten in place: on
# Apple Silicon the kernel keeps the old file's code signature cached, and a
# binary rewritten under it is killed at launch.
install: _build ## Install the build as PREFIX/bin/nuclis (PREFIX=~/.local by default)
	@mkdir -p "$(PREFIX)/bin"
	@rm -f "$(PREFIX)/bin/nuclis"
	@cp $(BIN) "$(PREFIX)/bin/nuclis"
	@echo "installed $(PREFIX)/bin/nuclis ($$("$(PREFIX)/bin/nuclis" --version))"
	@case ":$$PATH:" in *":$(PREFIX)/bin:"*) ;; *) echo "note: $(PREFIX)/bin is not on PATH";; esac
	@echo "shell completion: nuclis completion --help"

fmt: ## Format the Zig sources, build files, and Python scripts in place
	$(ZIG) fmt $(ZIG_SOURCES)
	$(RUFF) format scripts

watch: ## Compile errors on every save, in about 0.25 s (Ctrl-C to stop)
	$(ZIG) build check -fincremental --watch $(ARGS)

# ---- checks ----------------------------------------------------------------

# In order, cheapest first. The package boundary: the application packages
# reach inference through its public root only (the root build.zig already
# refuses any import outside the layering).
check: ## Every fast check, no GPU: formats, Python lint, input safety, kernel hashes, package boundaries, unit tests, manifests, benchmark records, scripts, docs facts, generated blocks, documents
	$(ZIG) fmt --check $(ZIG_SOURCES)
	$(RUFF) check scripts
	$(RUFF) format --check scripts
	$(PYRIGHT) scripts
	python3 scripts/repo/input-safety-check.py --self-test
	python3 scripts/repo/input-safety-check.py
	python3 scripts/repo/kernel-hashes-check.py --self-test
	python3 scripts/repo/kernel-hashes-check.py
	@if grep -rEn --include='*.zig' 'inference\.(models|audio|vision|families)\.' cli term app agent server; then \
	  echo "check: reach these through inference's public root" >&2; exit 1; \
	fi
	$(ZIG) build test --summary all
	$(ZIG) build verify-tool -Doptimize=$(OPT)
	$(VERIFY) --validate
	$(ZIG) build bench-tool -Doptimize=$(OPT)
	$(BENCH) --validate
	python3 scripts/lib/serve.py
	python3 scripts/app/tui-shot.py --self-test
	$(ZIG) build --prefix .zig-cache/docs-facts
	python3 scripts/repo/docs-gen.py --self-test
	python3 scripts/repo/docs-gen.py --check-facts $(DOCS_BIN)
	python3 scripts/repo/docs-gen.py --check
	python3 scripts/repo/docs-check.py --self-test
	python3 scripts/repo/docs-check.py

check-gpu: ## Metal kernel checks and active tiny-model checks (needs a Metal device, no download)
	$(ZIG) build test-metal $(METAL) $(ARGS)
	$(ZIG) build test-tiny $(METAL) $(ARGS)

# The gate runner over one verify.zon per family and the server's. A pass is
# remembered; ARGS=--no-cache runs it again. It fetches the corpora a selected
# gate reads into the main checkout's .zig-cache/data/.
verify: _build ## The gates the change selects (BASE=HEAD); NAME= for gates by name or pattern
	$(ZIG) build verify-tool -Doptimize=$(OPT)
	$(ZIG) build verify-harness -Doptimize=$(OPT)
	$(if $(NAME),$(VERIFY) --gate $(NAME) $(ARGS),$(VERIFY) --changed $(BASE) $(ARGS))

verify-all: _build ## Every gate, strict (every family, CPU, long context, full perplexities)
	$(ZIG) build verify-tool -Doptimize=$(OPT)
	$(ZIG) build verify-harness -Doptimize=$(OPT)
	$(VERIFY) --all --strict $(ARGS)

test-linux: ## The Linux build's tests on a Linux machine, through the main checkout's untracked scripts/local/test-linux.sh
	@if [ ! -x "$(TEST_LINUX)" ]; then \
	  echo "test-linux: $(TEST_LINUX) is missing or not executable; write it (untracked) to build with make build-linux and run the tests on a Linux machine" >&2; \
	  exit 1; \
	fi
	"$(TEST_LINUX)" $(ARGS)

fuzz: ## One fuzz test under the fuzzer for SECONDS (default 60): TARGET=NAME; without TARGET, the list
	python3 scripts/gate/fuzz.py $(if $(TARGET),--target $(TARGET) --seconds $(or $(SECONDS),60),--list) $(ARGS)

# ---- run and measure (always the freshly built binary) --------------------

# The workloads of bench/workloads.zon, the A/B speed loop against a saved
# base, the kernel benchmarks, and docs/benchmarks.md from bench/results/.
bench: _build ## Benchmark tool: ARGS='list | run NAME | ab ... | kernels ... | report'
	$(ZIG) build bench-tool -Doptimize=$(OPT)
	$(BENCH) $(ARGS)

shot: _build ## Drive `nuclis agent` in a Rex terminal and capture its screen: make shot ARGS='until=ready,60 capture=idle --stop' (scripts/app/tui-shot.py --help)
	python3 scripts/app/tui-shot.py --command "$(BIN) agent --backend $(BACKEND) --model $(MODEL)" $(ARGS)

# RUN="BINARY ARGS" launches that command instead of `bench`; under
# MODE=capture it must take `--capture PATH`, as a family check's --bench does.
trace: _build ## Metal System Trace of one `bench` run (or RUN="BINARY ARGS") under xctrace; MODE=capture: one decode step into a .gputrace for Xcode
ifeq ($(MODE),capture)
	mkdir -p $(dir $(CAPTURE_OUT)) && rm -rf "$(CAPTURE_OUT)"
	MTL_CAPTURE_ENABLED=1 $(if $(RUN),$(RUN) --capture "$(CAPTURE_OUT)",$(BIN) bench --backend metal --model "$(MODEL)" --prompt "$(PROMPT)" --max-tokens 8 \
	  --ctx-size 2048 --repeat 1 --warmup 0 --capture "$(CAPTURE_OUT)" $(ARGS))
	@echo "open $(CAPTURE_OUT)   # Xcode: Metal debugger, Performance / Counters"
else
	mkdir -p $(dir $(TRACE_OUT)) && rm -rf "$(TRACE_OUT)"
	DEVELOPER_DIR=$(XCODE_DEV) xcrun xctrace record --template 'Metal System Trace' --instrument 'Metal GPU Counters' \
	  --output "$(TRACE_OUT)" --no-prompt --launch -- \
	  $(if $(RUN),$(RUN),$(BIN) bench --backend metal --model "$(MODEL)" \
	  --prompt "$(PROMPT)" --max-tokens 64 --ctx-size 2048 --repeat 1 --warmup 1 $(ARGS))
	DEVELOPER_DIR=$(XCODE_DEV) xcrun xctrace export --input "$(TRACE_OUT)" --toc | grep -o '<table schema="metal-gpu[^"]*"' | sort -u
endif

# ---- generated files ---------------------------------------------------------

gen: _build ## Rewrite app/catalog.json, docs/facts.json, every generated block in the documents, and docs/benchmarks.md
	$(BIN) __index > app/catalog.json
	$(ZIG) build --prefix .zig-cache/docs-facts
	python3 scripts/repo/docs-gen.py --facts $(DOCS_BIN)
	$(ZIG) build bench-tool -Doptimize=$(OPT)
	$(BENCH) report

# ---- releases ----------------------------------------------------------------

release-draft: ## What landed since the last tag, the suggested version, where the highlights go
	python3 scripts/repo/release.py --self-test
	python3 scripts/repo/release.py draft $(ARGS)

release: ## On the user's word only: tag V=X.Y.Z on main, build & package dist/, and publish (scripts/repo/release.py tag)
	python3 scripts/repo/release.py tag "$(V)" $(ARGS)

# ---- housekeeping ----------------------------------------------------------

clean: ## Remove build outputs (keeps the caches and downloaded corpora)
	rm -rf zig-out

distclean: clean ## Also remove .zig-cache (builds, traces, results, and this tree's .zig-cache/data/)
	rm -rf .zig-cache
