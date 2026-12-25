"use client";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import data from "@/data/still.json";
import { money, type Currency } from "@/lib/format";

const Context = createContext<{ currency: Currency; flip: () => void }>({ currency: "INR", flip: () => {} });

export function CurrencyProvider({ children }: { children: ReactNode }) {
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
  return <Context value={{ currency, flip }}>{children}</Context>;
}

export function useMoney() {
  const { currency, flip } = useContext(Context);
  return { currency, flip, rate: currency === "INR" ? data.inr.rate : 1, show: (usd: number) => money(usd, currency, data.inr.rate) };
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
