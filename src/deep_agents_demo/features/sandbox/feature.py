"""What the agent is told about working in a sandbox, and in its chat folder."""
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import SystemMessage

from deep_agents_demo.core.feature import Feature


def sandbox_feature(workdir, openshell_skill=False, isolated=False) -> Feature:
    """Rules for working in a sandbox; with OpenShell, also its skill folder.

    ``isolated``: every chat has its own folder, named in the prompt on each model call.
    """
    if isolated:
        prompt = ("You are using a sandbox. Keep code and output in your chat folder, the working "
                  "folder named in this prompt; when a skill or the user names a path starting with /, "
                  "put it in your chat folder instead. "
                  "Local /instructions paths contain skills and the images the user attached "
                  "(uploads/); they are read-only except memories/, so create your own files in "
                  "your chat folder. ")
    else:
        prompt = (f"You are using a sandbox. Keep code and output under {workdir}; when a skill or "
                  f"the user names a path starting with /, put it under {workdir} instead. "
                  "Local /instructions paths contain skills and the images the user attached "
                  "(uploads/); they are read-only except memories/, so create your own files "
                  "under the workdir. ")
    if openshell_skill:
        # The sandbox skill describes the OpenShell image; offering it without that
        # sandbox misleads the agent (it told users to pip install inside /sandbox).
        prompt += ("Before your first shell command (execute), read the sandbox skill and "
                   "follow it for installing packages and handling blocked network access; "
                   "other tools don't need it. ")
    # Asking was not enough: the agent skipped the skill and tried pip, apt and
    # get-pip before finding uv. So execute is refused until the skill is read.
    return Feature(name="sandbox", prompt=prompt,
                   skill_dirs=("sandbox-skills/",) if openshell_skill else (),
                   needs_skill=(("execute", "sandbox"),) if openshell_skill else ())


class ChatFolderPrompt(AgentMiddleware):
    """Name the current chat's working folder on every model call.

    ``folder()`` is read each time, because the chat can change (/new, /switch, /rename) without
    the agent being rebuilt. Nothing is written to the conversation.
    """

    def __init__(self, folder):
        super().__init__()
        self.folder = folder

    def _with_folder(self, request):
        try:
            folder = self.folder()
        except ValueError:  # an unusable user or chat name: the commands refuse it, say nothing
            return request
        line = (f"\n\nYour working folder for this chat is {folder}. "
                "Keep your files there; other chats' folders are not accessible.")
        system = request.system_message
        if system is None:
            return request.override(system_message=SystemMessage(content=line.lstrip()))
        if isinstance(system.content, str):
            content = system.content + line
        else:
            content = [*system.content, {"type": "text", "text": line}]
        return request.override(system_message=SystemMessage(content=content))

    def wrap_model_call(self, request, handler):
        return handler(self._with_folder(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._with_folder(request))


def chat_folder_feature(folder) -> Feature:
    """The prompt line naming the chat's folder; ``folder()`` gives the current one."""
    return Feature(name="chat-folder", middleware=(ChatFolderPrompt(folder),))
