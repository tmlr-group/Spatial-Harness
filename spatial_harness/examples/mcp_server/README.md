# Spatial Harness MCP Server (MuJoCo 3D Spatial Tools)

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-tmlr-group-spatial-harness-5d9d3fb9/badge.svg)](https://www.tensorblock.co/mcp/servers/github-tmlr-group-spatial-harness-5d9d3fb9)

[![Spatial Harness MCP server](https://glama.ai/mcp/servers/tmlr-group/Spatial-Harness/badges/score.svg)](https://glama.ai/mcp/servers/tmlr-group/Spatial-Harness)

Give **Claude Desktop**, **Claude Code**, **Cursor**, **Codex**, or any MCP-compatible agent a deterministic **MuJoCo 3D physics engine** (`14 spatial execution tools` + scene compilers) in under 1 minute, with no GPU or vision servers required.

Browse the server's tool definitions, quality score, and test it online using [MCP Inspector on Glama](https://glama.ai/mcp/servers/tmlr-group/Spatial-Harness).

## Install (Single Lightweight Environment)

```bash
git clone https://github.com/tmlr-group/Spatial-Harness.git
cd Spatial-Harness
pip install -r spatial_harness/examples/mcp_server/requirements.txt
```

> **OpenGL backend:** `server.py` automatically selects `glfw` on macOS, `egl` on Linux with GPU, and `osmesa` on CPU-only Linux (install `libosmesa6-dev` on Ubuntu if running CPU-only). Override anytime via `MUJOCO_GL`.

## Connect to Your Agent

### Claude Code
```bash
claude mcp add spatial-harness -- python /ABSOLUTE/PATH/TO/Spatial-Harness/spatial_harness/examples/mcp_server/server.py
```

### Claude Desktop / Cursor (`claude_desktop_config.json` or `.cursor/mcp.json`)
```json
{
  "mcpServers": {
    "spatial-harness": {
      "command": "python",
      "args": [
        "/ABSOLUTE/PATH/TO/Spatial-Harness/spatial_harness/examples/mcp_server/server.py"
      ]
    }
  }
}
```

### Codex (`~/.codex/config.toml`)
```toml
[mcp_servers.spatial-harness]
command = "python"
args = ["/ABSOLUTE/PATH/TO/Spatial-Harness/spatial_harness/examples/mcp_server/server.py"]
```

## Available Tools (17 Total)

- **Scene setup (3):** `load_cognitive_map`, `load_metric_scene`, `reset_scene`
- **Viewpoint control (10):** `set_camera`, `turn_left`, `turn_right`, `turn_around`, `rotate_left`, `rotate_right`, `move_forward`, `move_backward`, `move_left`, `move_right`
- **Geometric queries (3):** `get_distances`, `get_current_view`, `describe_camera_motion`
- **Visual rendering (1):** `capture_image` (returns both the rendered PNG with 3D object labels and structured visibility/distance metadata)

## Try This Prompt in Claude / Cursor / Codex

> "Use `spatial-harness` to load a room with a `window` at `[4, 7]`, a `dressing table` at `[7, 4]`, and a `grey-green decorative wall` at `[4, 1]`, plus `View 1` at `[4, 4]` facing `up`. Start at `View 1`, turn 180°, and check what is behind you after the turn by rendering each step."

## Local Smoke Test

```bash
python spatial_harness/examples/mcp_server/smoke_test.py
```
