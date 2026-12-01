# podcast-viz — build and release.
#
# The Python code is frozen into one executable with PyInstaller. PyInstaller cannot cross-compile, so:
#   - macOS:   built here, shipped as a .dmg            (make dmg / make release)
#   - Linux:   built here on Linux, or by GitHub Actions (.tar.gz)
#   - Windows: built by GitHub Actions                   (.zip)  see .github/workflows/release.yml
# The version comes from the git tag and is written to _version.py before the build, so the artifact
# name, `podcast-viz --version` and the release tag always agree.

.PHONY: deps build dmg pack install test validate clean version release

NAME    := podcast-viz
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
PLAIN   := $(VERSION:v%=%)
OS      := $(shell uname -s | tr A-Z a-z)
ARCH    := $(shell uname -m)
VENV    := .venv
PY      := $(VENV)/bin/python
DIST    := dist
BIN     := $(DIST)/$(NAME)
DMG     := $(DIST)/$(NAME)_$(PLAIN)_$(ARCH).dmg
TARBALL := $(DIST)/$(NAME)_$(PLAIN)_$(OS)_$(ARCH).tar.gz
INSTALL_DIR := /usr/local/bin
TMP     := build/test

$(PY): requirements.txt
	python3 -m venv $(VENV)
	$(PY) -m pip install -q -r requirements.txt pyinstaller
	@touch $(PY)

deps: $(PY)

build: $(PY)
	echo '__version__ = "$(VERSION)"' > _version.py
	$(PY) -m PyInstaller --onefile --clean --noconfirm --log-level WARN --name $(NAME) \
		--distpath $(DIST) --workpath build/pyinstaller --specpath build cli.py
	$(BIN) --version

# macOS disk image: the executable plus a short install note.
dmg: build
	@test "$(OS)" = darwin || { echo "A .dmg can only be built on macOS."; exit 1; }
	rm -rf build/dmg $(DMG) && mkdir -p build/dmg
	cp $(BIN) build/dmg/
	printf '%s\n' 'podcast-viz $(VERSION)' '' \
		'Install:  sudo install -m 755 /Volumes/podcast-viz/podcast-viz /usr/local/bin/podcast-viz' \
		'The build is not signed. If macOS blocks it:  xattr -d com.apple.quarantine /usr/local/bin/podcast-viz' \
		'Also needed on PATH: ffmpeg (always), whisper-cli (subtitles).  brew install ffmpeg whisper-cpp' \
		'Docs: https://github.com/artschekoff/podcast-viz' > build/dmg/INSTALL.txt
	hdiutil create -quiet -volname $(NAME) -srcfolder build/dmg -ov -format UDZO $(DMG)
	@ls -lh $(DMG)

# The artifact for the current platform.
pack:
	@if [ "$(OS)" = darwin ]; then $(MAKE) dmg; else $(MAKE) build && tar -czf $(TARBALL) -C $(DIST) $(NAME) && ls -lh $(TARBALL); fi

install: build
	sudo install -m 755 $(BIN) $(INSTALL_DIR)/$(NAME)

# End-to-end check from source: render a synthetic tone, then a one-file batch. Needs ffmpeg.
test: $(PY)
	rm -rf $(TMP) && mkdir -p $(TMP)/in
	ffmpeg -v error -f lavfi -i "sine=frequency=220:duration=4,tremolo=f=3:d=0.9" $(TMP)/in/tone.wav
	$(PY) cli.py render $(TMP)/in/tone.wav $(TMP)/tone.mp4 --mix --segment 1 --words demo --height 360
	$(PY) cli.py batch $(TMP)/in $(TMP)/out --workers 1 --segment 2 --height 360
	@for f in $(TMP)/tone.mp4 $(TMP)/out/tone.mp4; do \
		ffprobe -v error -select_streams v -show_entries stream=height -of csv=p=0 $$f | grep -qx 360 || { echo "FAIL $$f"; exit 1; }; done
	@echo "tests passed"

validate: $(PY)
	$(PY) -m py_compile cli.py podcast_viz.py batch.py transcribe.py
	$(MAKE) test

clean:
	rm -rf build $(DIST) _version.py __pycache__

version:
	@echo $(VERSION)

# Release. Order matters: refuse on a dirty tree or unpushed commits, validate, build and check the
# artifact, and only then do what cannot be undone — tag and publish. Publishing the release triggers
# the GitHub Actions workflow that adds the Linux and Windows builds.
release:
	@set -e; \
	test "$(OS)" = darwin || { echo "Releases are cut on macOS (the .dmg is built locally)."; exit 1; }; \
	git diff --quiet && git diff --cached --quiet || { echo "Working tree is dirty; commit or stash first."; exit 1; }; \
	git rev-parse --abbrev-ref @{u} >/dev/null 2>&1 || { echo "No upstream tracking branch; push first."; exit 1; }; \
	test -z "$$(git log @{u}.. --oneline)" || { echo "You have unpushed commits; push first."; exit 1; }; \
	command -v gh >/dev/null || { echo "gh CLI is required."; exit 1; }; \
	$(MAKE) validate; \
	prev=$$(git describe --tags --abbrev=0 2>/dev/null || true); \
	current=$${prev:-v0.0.0}; \
	echo "Current version: $$current"; \
	printf "Bump type? [major/minor/patch] (default: patch): "; \
	read bump; \
	bump=$${bump:-patch}; \
	ver=$${current#v}; \
	major=$$(echo $$ver | cut -d. -f1); \
	minor=$$(echo $$ver | cut -d. -f2); \
	patch=$$(echo $$ver | cut -d. -f3); \
	case $$bump in \
		major) major=$$((major+1)); minor=0; patch=0 ;; \
		minor) minor=$$((minor+1)); patch=0 ;; \
		*)     patch=$$((patch+1)) ;; \
	esac; \
	new="v$${major}.$${minor}.$${patch}"; \
	printf "Tag and release %s? [y/N]: " "$$new"; \
	read confirm; \
	case $$confirm in [yY]*) ;; *) echo "Aborted."; exit 1 ;; esac; \
	$(MAKE) dmg VERSION=$$new; \
	dmg=$(DIST)/$(NAME)_$${new#v}_$(ARCH).dmg; \
	test -f "$$dmg" || { echo "$$dmg was not built."; exit 1; }; \
	test "$$($(BIN) --version)" = "$(NAME) $$new" || { echo "Binary reports the wrong version."; exit 1; }; \
	git tag $$new; \
	git push origin $$new; \
	gh release create $$new "$$dmg" --generate-notes $${prev:+--notes-start-tag $$prev} --title "$(NAME) $$new"; \
	notes=$$(gh release view $$new --json body -q .body); \
	gh release edit $$new --notes "$$(printf '%s\n\n%s\n' \
		'> **macOS:** the build is not signed. Copy `podcast-viz` out of the .dmg (see INSTALL.txt inside) and, if macOS blocks it, run `xattr -d com.apple.quarantine <path>`. Apple silicon only. Linux (.tar.gz) and Windows (.zip) builds are attached by CI a few minutes after the release. All builds need `ffmpeg` on PATH, and `whisper-cli` for subtitles.' \
		"$$notes")" >/dev/null; \
	echo "Released $$new"
