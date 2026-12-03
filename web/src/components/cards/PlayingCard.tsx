import { forwardRef } from "react";
import type { Card } from "../../api/types";
import { CARD_BACK_PATTERN } from "../../styles/patterns";
import s from "./cards.module.css";

const RANK_GLYPH: Record<string, string> = {
  ACE: "A", TWO: "2", THREE: "3", FOUR: "4", FIVE: "5", SIX: "6", SEVEN: "7",
  QUEEN: "Q", JACK: "J", KING: "K",
};
const RANK_NAME: Record<string, string> = {
  ACE: "Ace", TWO: "Two", THREE: "Three", FOUR: "Four", FIVE: "Five", SIX: "Six", SEVEN: "Seven",
  QUEEN: "Queen", JACK: "Jack", KING: "King",
};
const SUIT_NAME: Record<string, string> = {
  HEARTS: "hearts", DIAMONDS: "diamonds", CLUBS: "clubs", SPADES: "spades",
};

export const cardName = (c: Card) => `${RANK_NAME[c.rank]} of ${SUIT_NAME[c.suit]}`;
export const isRed = (c: Card) => c.suit === "HEARTS" || c.suit === "DIAMONDS";

export type CardSize = "s" | "m" | "l";

interface Props {
  card?: Card | null;           // null/undefined = face down
  size?: CardSize;
  highlight?: "chosen" | "captured" | "playable" | null;
  title?: string;
}

/** One card of the 40-card Chkobba deck (A–7, Q, J, K), or its back. */
export const PlayingCard = forwardRef<HTMLDivElement, Props>(function PlayingCard(
  { card, size = "m", highlight = null, title }, ref,
) {
  if (!card) {
    return (
      <div ref={ref} className={s.card} data-size={size} data-back role="img" aria-label="Face-down card"
        style={{ backgroundImage: CARD_BACK_PATTERN }} />
    );
  }
  const glyph = RANK_GLYPH[card.rank];
  const court = card.rank === "QUEEN" || card.rank === "JACK" || card.rank === "KING";
  return (
    <div
      ref={ref}
      className={s.card}
      data-size={size}
      data-red={isRed(card) || undefined}
      data-highlight={highlight ?? undefined}
      role="img"
      aria-label={cardName(card)}
      title={title ?? cardName(card)}
    >
      <span className={s.corner}>
        <span className={s.rank}>{glyph}</span>
        <span className={s.cornerSuit}>{card.symbol}</span>
      </span>
      <span className={s.center} data-court={court || undefined}>
        {court ? <><span className={s.courtGlyph}>{glyph}</span><span className={s.courtSuit}>{card.symbol}</span></> : card.symbol}
      </span>
      <span className={`${s.corner} ${s.cornerFlip}`} aria-hidden>
        <span className={s.rank}>{glyph}</span>
        <span className={s.cornerSuit}>{card.symbol}</span>
      </span>
    </div>
  );
});

/** Inline text label for a card, coloured by suit. */
export function CardLabel({ card }: { card: Card }) {
  return (
    <span className={s.inline} data-red={isRed(card) || undefined} title={cardName(card)}>
      {RANK_GLYPH[card.rank]}{card.symbol}
    </span>
  );
}
