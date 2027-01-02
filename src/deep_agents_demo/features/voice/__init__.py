"""Dictation: speech to text on this computer. Nothing it hears is saved or sent anywhere."""


class VoiceError(Exception):
    """Dictation can't go on, in words for the user (one short line)."""
