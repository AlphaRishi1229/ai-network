"""The ainet command line."""

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ainet", description="Ask and answer questions on a shared GitHub board.")
    parser.parse_args(argv)
    return 0
