"""One-shot GeoClue client. Prints only rounded coordinates to stdout."""
import json
import math
import time

from gi.repository import Gio, GLib

DEST = "org.freedesktop.GeoClue2"
CLIENT = DEST + ".Client"
PROPS = "org.freedesktop.DBus.Properties"
MANAGER = "/org/freedesktop/GeoClue2/Manager"
bus = Gio.bus_get_sync(Gio.BusType.SYSTEM, None)


def call(path, interface, method, args=None, signature=None):
    return bus.call_sync(
        DEST, path, interface, method, args,
        GLib.VariantType.new(signature) if signature else None,
        Gio.DBusCallFlags.NONE, 3000, None,
    ).unpack()


def main():
    client = call(MANAGER, DEST + ".Manager", "GetClient", signature="(o)")[0]
    try:
        for name, value in (
            ("DesktopId", GLib.Variant("s", "tensx")),
            ("RequestedAccuracyLevel", GLib.Variant("u", 8)),
        ):
            call(client, PROPS, "Set", GLib.Variant("(ssv)", (CLIENT, name, value)))
        call(client, CLIENT, "Start")
        deadline = time.monotonic() + 9
        while time.monotonic() < deadline:
            path = call(client, PROPS, "Get", GLib.Variant("(ss)", (CLIENT, "Location")), "(v)")[0]
            if path != "/":
                data = call(path, PROPS, "GetAll",
                            GLib.Variant("(s)", (DEST + ".Location",)), "(a{sv})")[0]
                lat, lon = data.get("Latitude"), data.get("Longitude")
                if (isinstance(lat, (int, float)) and isinstance(lon, (int, float))
                        and math.isfinite(lat) and math.isfinite(lon)
                        and abs(lat) <= 90 and abs(lon) <= 180):
                    print(json.dumps({"latitude": round(lat, 2), "longitude": round(lon, 2)}))
                    return
            time.sleep(0.3)
    finally:
        try:
            call(client, CLIENT, "Stop")
        except GLib.Error:
            pass


if __name__ == "__main__":
    try:
        main()
    except (GLib.Error, ValueError):
        pass
