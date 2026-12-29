"""The watch basket: stock codes the user keeps an eye on, in data/app/basket.json."""
from autotrade.app.symbol_list import SymbolList

_list = SymbolList("basket.json", full_message="바구니는 {n}종목까지입니다",
                   unreadable="바구니 파일(basket.json)을 읽을 수 없어 바꾸지 않았습니다")
MAX_ITEMS, UNREADABLE = _list.MAX_ITEMS, _list.UNREADABLE
path, load, add, remove = _list.path, _list.load, _list.add, _list.remove
