"""Task-specific reader questions; accepts public instruction, never scene answers."""

import re

YESNO=['Yes.','No.']

UNKNOWN='Cannot determine from this video.'

PICK_QUERY=('Is a bright white circular disk visibly present DIRECTLY UNDER the cube at the CENTER '
 'of this cropped video in any frame? Count only a disk beneath the central cube, '
 'not a neighboring cube. Select cannot determine if the central cube is ambiguous.')

PICK_OPTIONS=['Yes, a white circular disk is directly beneath the central cube.',
 'No such disk is visible beneath the central cube.','Cannot determine the central cube.']

ORDINALS=['first','second','third','fourth','fifth','sixth']


def requested_ordinal(instruction):
    text=instruction.lower()
    for i,w in enumerate(ORDINALS):
        if re.search(r'\b'+w+r'\b',text): return i+1
    m=re.search(r'\b([1-6])(?:st|nd|rd|th)\b',text)
    return int(m[1]) if m else None


def colors(instruction):
    return list(dict.fromkeys(re.findall(r'\b(red|green|blue)\b',instruction.lower())))


def bank(task,instruction,panel=False,active_color=None):
    if 'Unmask' in task and active_color is None:
        questions=[]
        for phase,c in enumerate(colors(instruction)):
            current=bank(task,instruction,panel,active_color=c)
            for q in current:q['phase']=phase
            questions.extend(current)
        assert questions,('Instruction does not identify a color',instruction)
        return questions
    context=('The left panel is the full scene. The right panel is a magnified crop of ONE candidate. '
             'The cyan box marks that candidate; it is not part of the scene. Focus on the center of the right panel. ' if panel else
             'This video follows one candidate. Focus on the object or table footprint at the CENTER of the crop. ')
    def choice(name,query,options,**extra):
        return dict(name=name,task='choice',query=context+query,options=options,**extra)
    if task=='PickHighlight':
        return [choice('legacy',PICK_QUERY,PICK_OPTIONS,kind='binary',yes_index=0,unknown_index=2),
            choice('short','Was there a WHITE circle directly under the central cube?',YESNO,kind='binary',yes_index=0),
            choice('contrast','Which observation describes the central cube?',
                ['A bright white circle appears directly beneath this cube.','No white circle appears beneath this cube.',UNKNOWN],kind='binary',yes_index=0,unknown_index=2)]
    if task=='VideoRepick':
        return [choice('legacy','During the initial demonstration, was THIS physical cube grasped, lifted and put down by the robot? '
                       'Ignore passive cube swaps and grasps of neighboring cubes. If identity or the event is not visible, select cannot determine.',
                       ['Yes, this cube was grasped and lifted.','No, this cube was not grasped and lifted.',UNKNOWN],kind='binary',yes_index=0,unknown_index=2),
            choice('short','Does the robot pick up the central cube?',YESNO,kind='binary',yes_index=0),
            choice('contrast','What happens to the central cube in the demonstration?',
                ['The robot grips this cube between its fingers and lifts it.','This cube stays on the table while the robot handles another cube.',UNKNOWN],kind='binary',yes_index=0,unknown_index=2),
            choice('negative','Does the central cube stay on the table WITHOUT being picked up by the robot?',YESNO,
                   kind='binary',yes_index=1),
            dict(name='event',task='grounding',query=context+'The robot closes its fingers around the central cube and lifts it off the table.',kind='grounding')]
    if 'Unmask' in task:
        requested=colors(instruction)
        assert requested,('Instruction does not identify a color',instruction)
        c=active_color
        return [choice('legacy',f'Does this same gray cover conceal the {c} cube, based on an earlier visible cube followed by covering? '
                       'Follow the same cover through swaps. A button press alone is not evidence of its contents.',
                       ['Yes, this cover hides that cube.','No, this cover does not hide that cube.',UNKNOWN],
                       kind='binary',yes_index=0,unknown_index=2,requested_color=c),
            choice('short',f'Was a {c.upper()} cube visible at the CENTER before it was covered?',YESNO,
                   kind='binary',yes_index=0,requested_color=c),
            choice('attribute','What COLOR cube is visible in the center before the gray cover hides it?',
                   ['A red cube.','A green cube.','A blue cube.','No colored cube; the center is empty.',UNKNOWN],
                   kind='color',classes=['red','green','blue','empty','unknown'],unknown_index=4,requested_color=c,requested_colors=requested),
            choice('contrast',f'Which statement describes the center before covering?',
                   [f'A {c} cube is visible in the center.',f'The center contains a different color cube or is empty.',UNKNOWN],
                   kind='binary',yes_index=0,unknown_index=2,requested_color=c)]
    if task=='VideoPlaceOrder':
        n=requested_ordinal(instruction)
        assert n is not None,('Ordinal not parsed from instruction',instruction)
        word=ORDINALS[n-1]
        return [choice('legacy',f'Original instruction: {instruction} Is the central target disk the destination of the requested ordinal completed placement? '
                       'Count releases, not frames or hovering; repeated views of one release are one event.',
                       ['Yes, this is the requested destination.','No, this is another destination.',UNKNOWN],kind='binary',yes_index=0,unknown_index=2),
            choice('short',f'Is this central circular pad where the cube is put down the {word.upper()} time?',YESNO,kind='binary',yes_index=0),
            choice('attribute','In the demonstration, in which order does the cube get put down onto THIS central pad? '
                       'Count only placements onto circular purple pads; ignore the final cleanup onto the bare table.',
                       [f'The {w} placement onto a pad.' for w in ORDINALS]+['The cube is never placed onto this pad.',UNKNOWN],
                       kind='ordinal',classes=[1,2,3,4,5,6,0,'unknown'],requested_ordinal=n,unknown_index=7),
            dict(name='event',task='grounding',query=context+'The cube is released onto the circular target pad at the center.',kind='grounding')]
    if task=='VideoPlaceButton':
        relation='before' if re.search(r'\bbefore\b',instruction.lower()) else 'after'
        # Official implementation uses target_1 = LAST after even if an
        # additional post-button placement onto target_3 occurs first.
        return [choice('legacy',f'Original instruction: {instruction} Does this target pad receive the cube at the requested placement? '
                       f'Use the LAST completed pad placement {relation} the demonstrated button press. Do not count hovering or cleanup onto bare table.',
                       ['Yes, this is the requested destination.','No, this is another destination.',UNKNOWN],kind='binary',yes_index=0,unknown_index=2),
            choice('short',f'Is the central pad the LAST pad where the cube is put down {relation.upper()} the robot presses the button?',
                   YESNO,kind='binary',yes_index=0),
            choice('attribute','What is the role of the placement onto the central circular pad relative to the button press?',
                   ['This is the LAST pad placement BEFORE the button press.','This is the LAST pad placement AFTER the button press.',
                    'This pad is used, but is not the last pad before or after the press.','The cube is never placed onto this pad.',UNKNOWN],
                   kind='button_role',classes=['last_before','last_after','other','never','unknown'],requested_role='last_'+relation,unknown_index=4),
            dict(name='event',task='grounding',query=context+'The cube is released onto the circular target pad at the center.',kind='grounding')]
    raise ValueError(task)

