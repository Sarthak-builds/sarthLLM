import { PageHeader } from '@/components/layout/PageHeader'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { useProject } from '@/data/useProject'
import { PretrainingTab } from './PretrainingTab'
import { SftTab } from './SftTab'

export default function TrainingPage() {
  const { training } = useProject()
  const hasContinued = !!training.continued
  return (
    <div>
      <PageHeader
        title="Training"
        description="How the 124M-parameter model was pretrained in two runs, what the curves show, and how instruction tuning went."
      />
      <Tabs defaultValue="pretraining">
        <TabsList className="h-auto max-w-full flex-wrap justify-start">
          <TabsTrigger value="pretraining">Pretraining (run 1)</TabsTrigger>
          {hasContinued && <TabsTrigger value="continued">Continued pretraining (run 2)</TabsTrigger>}
          <TabsTrigger value="sft">Instruction tuning (SFT)</TabsTrigger>
        </TabsList>
        <TabsContent value="pretraining" className="mt-4">
          <PretrainingTab />
        </TabsContent>
        {hasContinued && (
          <TabsContent value="continued" className="mt-4">
            <PretrainingTab run="continued" />
          </TabsContent>
        )}
        <TabsContent value="sft" className="mt-4">
          <SftTab />
        </TabsContent>
      </Tabs>
    </div>
  )
}
