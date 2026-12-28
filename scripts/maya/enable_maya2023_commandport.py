"""Open (or reopen) Maya 2023's localhost commandPort :7001 with Python 3 echoOutput fix.

Maya 2023's built-in maya.app.general.CommandPort.TcommandHandler.handle() has a
known Python 3 bug where echoing commandMessageQueue output calls
``self.wfile.write(str + resp_term)`` without encoding to UTF-8 bytes, raising
``TypeError: a bytes-like object is required, not 'str'`` and aborting the socket.

This script applies a safe in-memory runtime patch (without modifying Maya's
installation files in Program Files) and opens localhost port :7001 with
``sourceType="python", echoOutput=True`` for maya-mcp.
"""

import contextlib
import time

import maya  # type: ignore[import-not-found]
from maya import cmds, utils  # type: ignore[import-not-found]
from maya.app.general import CommandPort  # type: ignore[import-not-found]


def install_maya2023_commandport_patch():
    """Patch Maya 2023's CommandPort handler in memory for Python 3 echoOutput compatibility."""
    if getattr(CommandPort, "_maya_mcp_py3_patched", False):
        return

    encoding_type = CommandPort.encodingType

    def _safe_write(wfile, text):
        if isinstance(text, bytes):
            wfile.write(text)
        else:
            wfile.write(str(text).encode(encoding_type))

    def _patched_handle(self):
        try:
            if self.server.echoOutput:
                self.request.settimeout(1.5)
            while not self.server.die:
                try:
                    self.data = self.receiveData()
                except TimeoutError:
                    continue
                if self.data is None:
                    break

                if self.server.securityWarning:
                    utils.executeInMainThreadWithResult(self.postSecurityWarning)
                    if self.dialog_result is False:
                        _safe_write(
                            self.wfile,
                            maya.stringTable["y_maya_app_general_CommandPort.kExecutionDeniedByMaya"]
                            + self.resp_term,
                        )
                        self.wfile.flush()
                        return
                    if self.dialog_result is True:
                        self.server.securityWarning = False

                if self.server.echoOutput:
                    while not self.server.commandMessageQueue.empty():
                        try:
                            self.server.commandMessageQueue.get_nowait()
                        except Exception:
                            break

                response = utils.executeInMainThreadWithResult(self._languageExecute)
                _safe_write(self.wfile, response)

                if self.server.echoOutput:
                    while not self.server.commandMessageQueue.empty():
                        try:
                            msg = self.server.commandMessageQueue.get_nowait()
                        except Exception:
                            break
                        _safe_write(self.wfile, str(msg) + self.resp_term)

                self.wfile.flush()
        except OSError:
            pass

    def _patched_python_execute(self):
        lines = self.data.splitlines()
        if len(self.server.prefix) > 0:
            lines = [self.server.prefix + ' "' + cmds.encodeString(line) + ' "' for line in lines]
            self.data = "\n".join(lines)

        ns = dict(__import__("__main__").__dict__)
        ns.setdefault("cmds", cmds)

        outp = None
        if len(lines) == 1:
            with contextlib.suppress(Exception):
                outp = eval(self.data, ns, ns)
        if outp is None:
            try:
                exec(self.data, ns, ns)
                if self.server.outputVarName and self.server.outputVarName in ns:
                    outp = ns[self.server.outputVarName]
            except Exception as ex:
                outp = ex

        if self.server.returnNbCommands:
            outp = len(lines)
        if not self.server.sendResults:
            outp = ""

        if self.server.pickleOutput and self.server.sendResults:
            import pickle

            try:
                outp = str(pickle.dumps(outp))
            except pickle.PickleError as ex:
                outp = str(ex)
        elif not isinstance(outp, str):
            outp = str(outp)
        return outp + self.resp_term

    CommandPort.TcommandHandler.handle = _patched_handle
    CommandPort.TpythonCommandHandler._languageExecute = _patched_python_execute
    CommandPort._maya_mcp_py3_patched = True


def enable_maya_mcp_port(port=7001, reopen=True):
    """Apply the Maya 2023 patch and open localhost Python commandPort with echoOutput=True."""
    install_maya2023_commandport_patch()

    port_name = f":{port}"
    if cmds.commandPort(port_name, query=True):
        if not reopen:
            print(f"[maya-mcp] CommandPort {port_name} is already open (patched).")
            return
        cmds.commandPort(name=port_name, close=True)
        time.sleep(0.2)

    cmds.commandPort(name=port_name, sourceType="python", echoOutput=True)
    version = cmds.about(version=True)
    print(f"[maya-mcp] Maya {version} commandPort {port_name} opened (python, echoOutput=True, py3-patched).")


if __name__ == "__main__":
    enable_maya_mcp_port()
