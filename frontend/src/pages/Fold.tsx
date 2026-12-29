/** A long note folded away: the summary line stays, the text opens on demand. */
export default function Fold({ summary, children, open }: { summary: string; children: React.ReactNode; open?: boolean }) {
  return <details className="fold" open={open}><summary>{summary}</summary>{children}</details>
}
