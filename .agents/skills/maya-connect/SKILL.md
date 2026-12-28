---
name: maya-connect
description: Connect Antigravity to Autodesk Maya 2023 via maya-mcp on localhost:7001, verify the connection read-only, or inspect the Eugene lab facial simulation Maya asset (`neutral 260825 v15 made the teeth MESH.mb`).
---

# Connect Antigravity to Autodesk Maya 2023

Use this skill whenever connecting to Maya 2023, inspecting the lab facial model `.mb` asset, or troubleshooting localhost port `7001`.

## Architecture on This Workstation

- **MCP Server:** `maya-mcp` configured in `C:\Users\zpa18\.gemini\config\mcp_config.json` (`MAYA_MCP_CLAUDE_DESKTOP_COMPAT=true`, 71 underscore tools such as `maya_connect`, `scene_info`, `scene_open`, `nodes_list`, `mesh_info`).
- **Maya 2023 Auto-Start:** `C:\Autodesk\Maya\2023\scripts\userSetup.py` applies the Python 3 `CommandPort.py` bytes-encoding runtime patch and auto-opens localhost `:7001` (`sourceType="python"`, `echoOutput=True`).
- **Local Project Launcher:** `scripts/maya/Connect_Maya2023_MCP.bat` -> `scripts/maya/connect_maya2023_mcp.ps1`
- **Target Simulation Asset:** `C:\Users\zpa18\OneDrive - Simon Fraser University (1sfu)\physically based facial model\Eugene-lab-summer26\Maya file asset\different pose as rest pose_auto\neutral 260825 v15 made the teeth MESH.mb`

## Quick Procedure

1. If the `maya` MCP tools (`health_check`, `maya_connect`, `scene_info`, `nodes_list`) are loaded, call `maya_connect` and `scene_info` directly.
2. If Maya 2023 is offline or port `:7001` is closed, run the non-interactive quick-connect script:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File "scripts/maya/connect_maya2023_mcp.ps1" -NoPause
   ```
3. If Maya 2023 is already open without port `:7001`, run in Maya's **Script Editor (Python tab)**:
   ```python
   exec(open(r"C:\Users\zpa18\D_localDisk\2027spring_project\proj-b1-mri\scripts\maya\enable_maya2023_commandport.py", encoding="utf-8").read())
   ```
4. Always keep inspection read-only unless explicitly exporting meshes (`OBJ`/`FBX`/`NPZ`) to gitignored `data/sim_v15/` or `outputs/`. Never overwrite the OneDrive source `.mb` asset.
