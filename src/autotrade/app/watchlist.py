"""The watchlist: stock codes the user follows, in data/app/watchlist.json (a JSON list of
codes in the order they were added).

Only for looking: it is not the paper auto-buy basket (data/app/basket.json, `basket.py`) and
nothing in the engine or the auto rules reads it. At most as many as one page asks Toss for
(`tossview.MAX_SYMBOLS`)."""
from autotrade.app.symbol_list import SymbolList

_list = SymbolList("watchlist.json", full_message="관심 종목은 {n}개까지입니다",
                   unreadable="관심 종목 파일(watchlist.json)을 읽을 수 없어 바꾸지 않았습니다")
MAX_ITEMS, UNREADABLE = _list.MAX_ITEMS, _list.UNREADABLE
path, load, add, remove = _list.path, _list.load, _list.add, _list.remove
