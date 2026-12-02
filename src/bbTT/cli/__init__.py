# The command line of the package, read bottom-up:
#   types.py    validators used as argparse ``type=``
#   flags.py    one function per flag, each adds exactly one argument
#   groups.py   bundles of flags that depend on each other (plain, or as a mutually exclusive choice)
#   builder.py  ParserBuilder: a tool names groups and flags, gets a parser, parses
# Every argument of every bbtt-* tool is defined here; the tools themselves only name what they take.
from bbTT.cli.builder import ParserBuilder

__all__ = ["ParserBuilder"]
