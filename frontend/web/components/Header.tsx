"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useMoney } from "./Currency";

const PAGES = [
  ["/", "Still room"],
  ["/replay/", "Replay"],
  ["/proof/", "Proof sheet"],
  ["/logbook/", "Logbook"],
] as const;

export function Header() {
  const at = usePathname();
  const { currency, flip } = useMoney();
  const turn = () => {
    const root = document.documentElement;
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem("theme", root.dataset.theme);
  };
  return (
    <header className="head">
      <div className="wrap">
        <Link href="/" className="mark">
          <svg viewBox="0 0 26 30" aria-hidden="true" fill="none" strokeLinecap="round" strokeWidth="3">
            <path d="M2 15V8a6 6 0 0 1 12 0v3" stroke="var(--copper)" />
            <path className="drop" d="M14 16c3 4 5 6 5 8.600a5 5 0 0 1-10 0c0-2.600 2-4.600 5-8.600Z" fill="var(--verdigris)" />
          </svg>
          Distill
        </Link>
        <nav aria-label="Pages">
          {PAGES.map(([href, name]) => (
            <Link key={href} href={href} aria-current={at === href || at === href.slice(0, -1) ? "page" : undefined}>
              {name}
            </Link>
          ))}
        </nav>
        <div className="tools">
          <button className="tool" onClick={flip} aria-label={`Show money in ${currency === "INR" ? "dollars" : "rupees"}`}>
            <span>{currency === "INR" ? "₹" : "$"}</span>
          </button>
          <button className="tool" onClick={turn} aria-label="Change between the light and dark theme">
            <svg viewBox="0 0 21 21" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
              <circle cx="10.500" cy="10.500" r="8" />
              <path d="M10.500 2.500a8 8 0 0 1 0 16Z" fill="currentColor" stroke="none" />
            </svg>
          </button>
        </div>
      </div>
    </header>
  );
}
