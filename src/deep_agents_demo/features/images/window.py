"""Only the latest images reach the model; older ones become a note. So do all of them while the
provider can't check images, so that one picture doesn't block its whole chat."""
import time
from collections.abc import Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage, ToolMessage

from deep_agents_demo.core.messages import has_image, without_images
from deep_agents_demo.features.images.uploads import KEEP_IMAGES
from deep_agents_demo.providers.chat import screening_down

BLOCKED_SECONDS = 300  # how long images are left out before one is tried again


class ImageWindow(AgentMiddleware):
    """Send only the latest images to the model: each image costs many tokens on
    every call. Older images become a note; the agent can read_file them again.
    The saved conversation is not changed."""

    def __init__(self, keep: int = KEEP_IMAGES, notify: Callable[[str], None] | None = None,
                 provider: str = "The provider"):
        super().__init__()
        self.keep = keep
        self.notify = notify or (lambda message: None)
        self.blocked_note = (f"{provider} is not accepting images at the moment; answering without them. "
                             "They stay in the chat and are tried again later.")
        self._blocked_until = 0.0
        self._told: str | int | None = None  # the user message whose images were last said to be left out

    def _request(self, request):
        with_images = [i for i, m in enumerate(request.messages)
                       if isinstance(m, (HumanMessage, ToolMessage)) and has_image(m)]
        old = set(with_images[:-self.keep] if self.keep else with_images)
        if not old:
            return request
        note = "[earlier image not shown again; read_file its path to look at it]"
        messages = [without_images(m, note) if i in old else m for i, m in enumerate(request.messages)]
        return request.override(messages=messages)

    def _without_any(self, request):
        """The request with no image at all, or None when it has none."""
        if not any(has_image(m) for m in request.messages):
            return None
        note = ("[image not shown: the provider can't check images right now. Say so if the answer depends on it; "
                "don't guess what it shows, and don't open it again]")
        return request.override(messages=[without_images(m, note) if has_image(m) else m for m in request.messages])

    def _prepared(self, request):
        request = self._request(request)
        if time.monotonic() < self._blocked_until:
            bare = self._without_any(request)
            if bare is not None:
                asked = next((m for m in reversed(request.messages) if isinstance(m, HumanMessage)), None)
                if asked is not None and has_image(asked):  # just attached: an older image was told about
                    self._tell(request)
                return bare
        return request

    def _after(self, error, request):
        """The request to send instead after ``error``; raises it when leaving out images can't help."""
        bare = self._without_any(request) if screening_down(error) else None
        if bare is None:
            raise error
        self._blocked_until = time.monotonic() + BLOCKED_SECONDS
        self._tell(request)
        return bare

    def _tell(self, request) -> None:
        """Say it to the user, once per message of theirs."""
        asked = next((m for m in reversed(request.messages) if isinstance(m, HumanMessage)), None)
        key = None if asked is None else asked.id or id(asked)
        if key is None or key != self._told:
            self._told = key
            self.notify(self.blocked_note)

    def wrap_model_call(self, request, handler):
        request = self._prepared(request)
        try:
            return handler(request)
        except Exception as error:
            bare = self._after(error, request)
        return handler(bare)

    async def awrap_model_call(self, request, handler):
        request = self._prepared(request)
        try:
            return await handler(request)
        except Exception as error:
            bare = self._after(error, request)
        return await handler(bare)
