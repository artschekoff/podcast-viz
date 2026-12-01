"""podcast-viz: audio recordings -> audio-reactive video with animated subtitles.

  podcast-viz render SRC OUT [options]            one video
  podcast-viz batch SRC_DIR OUT_DIR [options]     a whole folder
  podcast-viz transcribe SRC WORDS.json [options] word timestamps via whisper.cpp
  podcast-viz --version

Run `podcast-viz <command> --help` for the options of a command.
"""
import sys

try:
    from _version import __version__  # written by `make build`
except ImportError:
    __version__ = "dev"


def main():
    args = sys.argv[1:]
    if args[:1] in (["--version"], ["-V"]):
        print(f"podcast-viz {__version__}")
    elif args[:1] == ["render"]:
        del sys.argv[1]
        sys.argv[0] = "podcast-viz render"
        import podcast_viz  # noqa: F401  the renderer runs on import
    elif args[:1] == ["batch"]:
        del sys.argv[1]
        sys.argv[0] = "podcast-viz batch"
        import batch
        batch.main()
    elif args[:1] == ["transcribe"]:
        del sys.argv[1]
        sys.argv[0] = "podcast-viz transcribe"
        import transcribe
        transcribe.main()
    else:
        print(__doc__.strip())
        sys.exit(0 if args[:1] in ([], ["-h"], ["--help"]) else 2)


if __name__ == "__main__":
    main()
