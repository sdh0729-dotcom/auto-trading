// The order screen's helpers: an amount becomes a quantity, the price steps by one tick.
// Nothing is sent from here: the server works out the order again at the review.
(function () {
  var form = document.getElementById("orderform");
  if (!form) return;
  document.body.classList.add("js");
  var price = form.elements.price, qty = form.elements.quantity, amount = form.elements.amount;
  var fee = parseFloat(form.dataset.fee) || 0;
  var bands = String(form.dataset.ticks || "").split(",").filter(Boolean).map(function (b) {
    var p = b.split(":");
    return { upper: p[0] === "max" ? Infinity : parseInt(p[0], 10), tick: parseInt(p[1], 10) };
  });
  function tickAt(p) {                          // the tick of the band that holds p
    for (var i = 0; i < bands.length; i++) if (p < bands[i].upper) return bands[i].tick;
    return 0;
  }
  var last = parseInt(form.dataset.price, 10) || 0;
  var cash = parseInt(form.dataset.cash, 10) || 0;
  var sellable = parseInt(form.dataset.sellable, 10) || 0;
  var note = document.getElementById("estimate");
  function num(text) { return parseInt(String(text).replace(/[^0-9]/g, ""), 10) || 0; }
  function won(n) { return n.toLocaleString("ko-KR") + "원"; }
  function side() { return form.querySelector("input[name=side]:checked").value; }
  function unit() {
    var market = form.querySelector("input[name=order_type]:checked").value === "MARKET";
    return (market || !num(price.value)) ? last : num(price.value);
  }
  function show() {
    var q = num(qty.value), u = unit();
    note.textContent = (q && u) ? "예상 " + q + "주 × " + won(u) + " = " + won(q * u) : "";
  }
  // An amount is only shown as an estimate: the quantity is left empty and the server works
  // it out again, with the price and slippage of that moment, so it never costs more.
  function fromAmount() {
    var u = unit(), a = num(amount.value);
    qty.value = "";
    if (!u || !a) { show(); return; }
    var q = Math.floor(a / (u * (1 + fee)));
    note.textContent = q > 0 ? "약 " + q + "주 (" + won(a) + " 안에서, 주문 확인 때 다시 계산합니다)"
                             : "이 금액으로는 1주도 살 수 없습니다";
  }
  amount.addEventListener("input", fromAmount);
  price.addEventListener("input", function () { if (num(amount.value)) fromAmount(); else show(); });
  qty.addEventListener("input", function () { amount.value = ""; show(); });
  form.addEventListener("change", function () { if (num(amount.value)) fromAmount(); else show(); });
  form.addEventListener("click", function (e) {
    var b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.step && bands.length) {
      var now = num(price.value) || last;
      var up = parseInt(b.dataset.step, 10) > 0;
      var next = up ? now + tickAt(now) : now - tickAt(now - 1);
      if (now && next > 0) price.value = String(next);
      if (num(amount.value)) fromAmount(); else show();
    } else if (b.dataset.amount) {
      amount.value = b.dataset.amount === "max" ? String(cash) : b.dataset.amount;
      form.querySelector("input[name=side][value=BUY]").checked = true;
      fromAmount();
    } else if (b.dataset.all) {
      form.querySelector("input[name=side][value=SELL]").checked = true;
      amount.value = "";
      qty.value = sellable ? String(sellable) : "";
      show();
    }
  });
  show();
})();
