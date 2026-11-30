# Lets the package run as `python -m findoc ...`: import the Typer CLI app...
from findoc.cli import app

# ...and hand control to it (it parses sys.argv and runs the chosen command).
app()
