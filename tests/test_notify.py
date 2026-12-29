from autotrade import notify


def test_the_same_key_rings_once_an_hour_and_failures_do_not_raise():
    t = [0.0]
    sent = []
    clock = lambda: t[0]  # noqa: E731
    assert notify.alert("k1", "a", now=clock, send=sent.append)
    assert not notify.alert("k1", "a", now=clock, send=sent.append)
    t[0] = 3601
    assert notify.alert("k1", "a", now=clock, send=sent.append)
    assert notify.alert("k2", "b", now=clock, send=sent.append)
    assert sent == ["a", "a", "b"]

    def boom(text):
        raise OSError

    assert notify.alert("k3", "c", now=clock, send=boom) is False


def test_it_is_off_under_pytest():
    assert not notify.enabled()
