# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The conftest `_no_network` guard: an off-host connect fails the test instead of quietly egressing."""

import socket

import pytest


def test_a_connect_off_the_host_fails_the_test():
    with pytest.raises(pytest.fail.Exception, match="never leaves the process"):
        socket.create_connection(("192.0.2.1", 443), timeout=0.5)  # TEST-NET-1: documentation-only


def test_loopback_stays_reachable():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=1):
            pass
