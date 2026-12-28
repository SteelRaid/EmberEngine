"""emberengine command line: version / info / delegate to ashen-easy."""
import argparse
import platform
import sys

from . import __version__


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Anything that is not our own flag is an ashen-easy scene command
    # (check/preview/render/presets/film/help), delegated unchanged.
    if argv and argv[0] not in ("--version", "-V", "--info", "-h", "--help"):
        from ashen_easy.cli_easy import main as easy_main

        return easy_main(argv)
    parser = argparse.ArgumentParser(
        prog="emberengine",
        description="EmberEngine - 3D filmmaking for AI agents. "
        "Scene commands (check/preview/render/presets/film/help) are "
        "delegated to ashen-easy; see docs/CHEAT_SHEET.md.",
    )
    parser.add_argument("--version", "-V", action="version",
                        version=f"emberengine {__version__}")
    parser.add_argument("--info", action="store_true",
                        help="print version/platform and exit")
    args = parser.parse_args(argv)
    if args.info:
        print(f"emberengine {__version__}")
        print(f"python {platform.python_version()} ({platform.machine()})")
        print("easy API: from ashen_easy import make_scene, make_video, check")
        print("docs: docs/CHEAT_SHEET.md, docs/PACKAGING.md")
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
