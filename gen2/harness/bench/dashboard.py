"""Dashboard CLI:  python -m bench.dashboard export|html|png|all"""
import sys

def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    from bench.figspec import export
    if cmd in ("export", "all", "html", "png"):
        export.main()
    if cmd in ("html", "png", "all"):
        from bench.render import build
        if cmd in ("html", "all"):
            build.write_html()
        if cmd in ("png", "all"):
            build.write_png()

if __name__ == "__main__":
    main()
