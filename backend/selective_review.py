"""R11: offer review only for a possible gain in availability. Never rank by score."""
import time
import motion_estimate


def available(motion):
    return {row['key'] for row in motion['items'] if row['score'] is not None}


def decision(sess, result, reference, seg, probe=motion_estimate.estimate):
    gate = result['score_evidence']
    current = result['motion_estimate']
    ev = result.get('contact_evidence') or {}
    c = result['contact']
    def quiet(why):
        return dict(prompt=False, reason=why)
    if ev.get('state') == 'user_selected' or current['source'] == 'manual':
        return quiet('selected')
    if (not seg or sess.get('view') != 'side_hitting_arm' or
            not (result.get('view_evidence') or {}).get('standard') or
            gate.get('hand_conflict') or sess.get('hand_conflict') or
            sess['landmarks'].get('presentation_clock', {}).get('state') != 'uniform'):
        return quiet('ineligible')
    if gate.get('contact_supported') or ev.get('independent_match') or current['source'] != 'motion':
        return quiet('automatic_anchor')
    base = available(current)
    if len(base) == 5:
        return quiet('complete')
    missing = {row['key'] for row in current['items'] if row['score'] is None and
               row['reason'] and set(row['reason']) <= {'confirm', 'spread'}}
    if not missing:
        return quiet('independent_gap')
    q = ev.get('local_turn') or {}
    win = q.get('interval')
    if (ev.get('pose_preview') != 'local_turn_preview' or q.get('method') != 'two_flights'
            or q.get('state') != 'turn_preview' or q.get('frame') != c or q.get('coarse')
            or (q.get('rim') or {}).get('status') == 'inconsistent_rim'
            or not isinstance(win, (tuple, list)) or len(win) != 2 or
            not all(isinstance(i, int) for i in win)):
        return quiet('no_bounded_turn')
    a, b = win
    if not (seg[0] < a <= c <= b < seg[1] and 1 <= b-a <= 2):
        return quiet('outside')
    # Same unedited automatic start and isolated bounds as a user selecting a frame.
    # No mutation, ranking, returned scores, repeated video decode or network fetch.
    for t in sorted(range(a,b+1), key=lambda i: abs(i-c)):
        trial = dict(ev, state='user_selected', selected_frame=t, auto_state=ev.get('state'))
        estimate = probe(sess['landmarks'], result['hand'], sess['view'], t, current['start'],
                         current['bounds'], trial, gate, reference)
        keys = available(estimate)
        if base < keys and keys & missing:
            return dict(prompt=True, reason='possible_gain', interval=[a,b])
    return quiet('no_gain')


def attach(sess, result, reference, seg):
    start = time.perf_counter()
    try:
        hint = decision(sess, result, reference, seg)
    except (ArithmeticError, KeyError, IndexError, TypeError, ValueError, RuntimeError):
        # A failed secondary calculation cannot suppress the original report.
        hint = dict(prompt=False, reason='probe_unavailable')
    hint['elapsed_ms'] = round((time.perf_counter()-start)*1000, 3)
    result['contact_review'] = hint

