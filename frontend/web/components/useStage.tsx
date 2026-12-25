"use client";
import { useEffect, useRef, useState, type RefObject } from "react";
import { Stage, type Play, type Scene } from "./stage";
import css from "./stage.module.css";

/** Somebody asked their computer for less motion. */
export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Puts the two creatures behind a page. Its sections carry `data-chapter`; `<World>` goes inside `root`. */
export function useStage<C extends string>(play: Play<C>, first: C, film = false) {
  const root = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const air = useRef<HTMLDivElement>(null);
  const stage = useRef<Stage<C> | null>(null);
  const [chapter, setChapter] = useState<C>(first);
  const [scene, setScene] = useState<Scene | null>(null);
  useEffect(() => {
    const { dataset } = document.documentElement;
    const onChapter = (c: C) => {
      dataset.chapter = c;
      setChapter(c);
    };
    stage.current = new Stage<C>(canvas.current!, air.current!, root.current!, { ...play, still: calm(), film: film && !location.hash, onChapter, onScene: setScene });
    return () => {
      stage.current?.close();
      stage.current = null;
      delete dataset.chapter;
    };
    // the play of a page never changes
  }, []);
  useEffect(() => {
    if (scene) document.documentElement.dataset.scene = scene;
    return () => void delete document.documentElement.dataset.scene;
  }, [scene]);
  return { root, stage, chapter, scene, world: { canvas, air } };
}

export function World({ canvas, air }: { canvas: RefObject<HTMLCanvasElement | null>; air: RefObject<HTMLDivElement | null> }) {
  return (
    <>
      <canvas ref={canvas} className={css.world} aria-hidden="true" />
      <div ref={air} className={css.air} aria-hidden="true" />
    </>
  );
}
