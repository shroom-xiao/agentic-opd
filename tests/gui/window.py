"""Minimal X11 window used by the graphical tool integration test."""
import ctypes as c
from pathlib import Path

x11 = c.CDLL("libX11.so.6")
pointer, window_id = c.c_void_p, c.c_ulong


def bind(name, result, *parameters):
    function = getattr(x11, name)
    function.restype = result
    function.argtypes = parameters
    return function


display = bind("XOpenDisplay", pointer, c.c_char_p)(None)
if not display:
    raise RuntimeError("X11 display is unavailable")
screen = bind("XDefaultScreen", c.c_int, pointer)(display)
root = bind("XRootWindow", window_id, pointer, c.c_int)(display, screen)
create = bind(
    "XCreateSimpleWindow", window_id, pointer, window_id, c.c_int, c.c_int,
    c.c_uint, c.c_uint, c.c_uint, c.c_ulong, c.c_ulong,
)
window = create(display, root, 25, 25, 350, 220, 1, 0, 0xFFFFFF)
bind("XStoreName", c.c_int, pointer, window_id, c.c_char_p)(display, window, b"AgenticOPD")
bind("XSelectInput", c.c_int, pointer, window_id, c.c_long)(display, window, 1)
bind("XMapWindow", c.c_int, pointer, window_id)(display, window)
bind("XFlush", c.c_int, pointer)(display)
next_event = bind("XNextEvent", c.c_int, pointer, pointer)
lookup = bind("XLookupString", c.c_int, pointer, pointer, c.c_int, pointer, pointer)
event = (c.c_long * 24)()
buffer = c.create_string_buffer(32)
typed = bytearray()
while True:
    next_event(display, event)
    if c.cast(event, c.POINTER(c.c_int))[0] != 2:  # KeyPress
        continue
    size = lookup(event, buffer, len(buffer), None, None)
    for value in buffer.raw[:size]:
        if value == 13:
            Path("/workspace/gui-result").write_bytes(bytes(typed))
        else:
            typed.append(value)
