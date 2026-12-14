# When does keeping a better edit backfire?

## 0:00–0:35 | Point to the two arrows

A customer writes, “I was charged. I want a refund.” Our classifier says shipping. Why? The ticket came through the app.

Suppose you could fix that mistake by deleting one word, but your development score would drop fourteen points. Would you do it?

We gave two search strategies eight edits each. One starts fresh every time. The other builds on each improvement. Look at the arrows: the same strategy wins on the left and loses on the right.

## 0:35–1:35 | Cover the last two columns of the ticket table

On our synthetic tickets, the channel tag predicts the right intent ninety-two percent of the time in training. On new tickets, it tells you nothing. On our stress test, it points you the wrong way.

Iteration wins on four of five seeds. But watch the last decision on seed four. The classifier already scores nearly ninety-nine on Dev. Remove the tag, and that falls to eighty-five. Under our rule, the edit is out.

Now look at the other columns. We scored the discarded edit afterwards. Ordinary held-out performance barely moves. On the stress test, removing the tag buys almost six points. The rule preserved exactly the shortcut we wanted to lose.

## 1:35–2:35 | Move to the dialogue table

What if the thing you keep is a design choice? We asked a language model to answer questions about long conversations. The starter retrieves five memories. Both searches eventually ask for ten. But one of them has already decided to compress the evidence.

Independent search can pass eight segments to the reader. Iteration keeps a six-segment limit. Each accepted step improved Dev, yet the single retrieval edit did better on its own. On unseen conversations, independent search scored 0.4041 and iteration scored 0.3950.

So why not just give the model everything? In one example, fifteen memories led it to answer a question about the start of a collaboration with the date of a later tour. Six got the date right.

## 2:35–3:35 | Trace the bars from eight to twelve

Our eight edits never tested a larger compression cap. In a separate experiment we held the candidate pool at twelve and varied how many segments survived. We also tried protecting the two highest-ranked hits while changing how similar memories were merged.

At eight, look at that tall purple bar. It’s the biggest development gain. The green bar next to it is almost invisible. That’s how little of the gain carried over. At twelve, both bars go below zero.

Ranking the rows by Dev, ten wins among protected settings. Across the full grid, twelve without protection wins. Those are two different comparisons.

## 3:35–4:00 | Return to the ticket

The grid is exploratory. We scored every row, with no outcome feedback on unseen conversations. We only had two conversations per split.

Back to that refund ticket. If the channel can change tomorrow, today’s score can reward the wrong habit. Before keeping an improvement, ask what it makes harder to change later.

---

**If asked about 0.853:** That is held-out macro F1 for a separate reference built with different features. The rejected seed 4 edit scored 0.828.

**If asked about leakage:** The search selected on Dev. Zero Sealed votes show that labels did not update ranking there. They do not prove a single evaluation. The grid was ranked retrospectively.
