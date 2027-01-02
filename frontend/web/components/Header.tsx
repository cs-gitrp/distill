"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useMoney } from "./Currency";

const PAGES = [
  ["/", "Home"],
  ["/replay/", "Replay"],
  ["/proof/", "Proof"],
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
        <div className="plate" data-plate>
          <Link href="/" className="mark">distill</Link>
        </div>
        <div className="plate" data-plate>
        <nav aria-label="Pages">
          {PAGES.map(([href, name]) => (
            <Link key={href} href={href} aria-current={at === href || at === href.slice(0, -1) ? "page" : undefined}>
              {name}
            </Link>
          ))}
        </nav>
        <div className="tools">
          {/* only where there is money on the page */}
          {at.startsWith("/replay") && <button className="tool" onClick={flip} aria-label={`Show money in ${currency === "INR" ? "dollars" : "rupees"}`}>
            <span>{currency === "INR" ? "₹" : "$"}</span>
          </button>}
          <button className="tool" onClick={turn} aria-label="Change between the light and dark theme">
            <svg viewBox="0 0 21 21" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
              <circle cx="10.500" cy="10.500" r="8" />
              <path d="M10.500 2.500a8 8 0 0 1 0 16Z" fill="currentColor" stroke="none" />
            </svg>
          </button>
        </div>
        </div>
      </div>
    </header>
  );
}
