---
layout: leetcode-entry
title: "2097. Valid Arrangement of Pairs"
permalink: "/leetcode/problem/2026-12-06-2097-valid-arrangement-of-pairs/"
leetcode_ui: true
entry_slug: "2026-12-06-2097-valid-arrangement-of-pairs"
---

[2097. Valid Arrangement of Pairs](https://leetcode.com/problems/valid-arrangement-of-pairs/solutions/8636429/kotlin-rust-by-samoylenkodmitry-yb7r/) hard
[substack](https://dmitriisamoilenko.substack.com/p/06122026-2097-valid-arrangement-of?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/peAKCFmz5P0)

https://dmitrysamoylenko.com/leetcode/

![06.12.2026.webp](/assets/leetcode_daily_images/06.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1564

#### Problem TLDR

Walk all edges without lifting a finger

#### Intuition

Hierholzer’s algo to remember:
* DFS and remove nodes as soon as you visit them
* in post order backtrack add nodes to the result - this is the reversed walk path

#### Approach

* don't spend too much time inventing algorithm with a name on it

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun validArrangement(p: Array<IntArray>) = buildList {
        val g = p.groupByTo(hashMapOf(), { it[0] }) { it[1] }; val d = p.groupBy { it[1] }
        val s = arrayListOf(g.keys.find { g[it]!!.size > (d[it]?.size ?: 0) } ?: p[0][0])
        while (s.any()) g[s.last()]?.removeLastOrNull()?.let(s::add) ?: add(s.removeLast())
    }.reversed().windowed(2)
```
```rust
    pub fn valid_arrangement(p: Vec<Vec<i32>>) -> Vec<Vec<i32>> {
        let mut g = p.iter().into_group_map_by(|e| e[0]);
        let d = p.iter().counts_by(|e| e[1]);
        let mut s = vec![*g.keys().find(|&k| d.get(k) < Some(&g[k].len())).unwrap_or(&p[0][0])];
        from_fn(|| { while let Some(v) = g.entry(*s.last()?).or_default().pop() { s.push(v[1]) } s.pop() })
            .collect_vec().windows(2).rev().map(|w| vec![w[1], w[0]]).collect()
    }
```

