"use client";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { money, type Currency } from "@/lib/format";

const Context = createContext<{ currency: Currency; flip: () => void; inr: number }>({ currency: "INR", flip: () => {}, inr: 1 });

/** `inr` is what a dollar costs in rupees. */
export function CurrencyProvider({ inr, children }: { inr: number; children: ReactNode }) {
  const [currency, set] = useState<Currency>("INR");
  useEffect(() => {
    if (localStorage.getItem("currency") === "USD") set("USD");
  }, []);
  const flip = () =>
    set((c) => {
      const next = c === "INR" ? "USD" : "INR";
      localStorage.setItem("currency", next);
      return next;
    });
  return <Context value={{ currency, flip, inr }}>{children}</Context>;
}

export function useMoney() {
  const { currency, flip, inr } = useContext(Context);
  return { currency, flip, show: (usd: number) => money(usd, currency, inr) };
}

/** An amount, with its sign a little smaller than the figures. */
export function Money({ usd }: { usd: number }) {
  const text = useMoney().show(usd);
  return (
    <span className="mono">
      <span className="sign">{text[0]}</span>
      {text.slice(1)}
    </span>
  );
}
