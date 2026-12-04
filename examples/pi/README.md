# Optional pi MCP client

The core MCP server and provider adapters do not require pi. This example additionally needs an external `pi` executable with its `builtin:mcp` extension and RPC interface, and the user's own provider authentication. These tools and subscriptions are not installed by this repository. `clean_pi.ts` uses Node.js `node:fs` and the external client's extension API.

Start the game server, set `PI_EXAMPLE_AUTH_FILE` to your own authentication file, then run `python examples/pi/room_driver.py --policy pi --out outputs/pi-example`. The example creates a temporary 0600 authentication copy and removes it when finished. Never commit authentication or run outputs. Check the installed client's supported options before using the integration.

Without `--policy pi`, the example selects the first legal MCP option. It still needs game resources. `--reference` is an optional development comparison requiring explicitly configured `STS2_REFERENCE_PYTHON` and `STS2_REFERENCE_WORKER`; it is not needed for normal use. See `python examples/pi/room_driver.py --help` and `docs/COMMANDS_VERIFIED.md` for the tested scope.
